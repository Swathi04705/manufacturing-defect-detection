"""Combine the five rounds of one experiment. It reads saved results and never opens an image or a model.

    python training/summarise.py results/mobilenet_v2_pilot

Before testing, it checks that the five runs belong together and shows their validation results.
After all five rounds have been tested, it writes the final test result to the 'summary' folder.
"""
import argparse
import csv
import json
import sys
import tomllib
from pathlib import Path

import numpy as np

from dataset import FOLDS, load_split, select
from metrics import PROTOCOL, draw_confusion, scores

MEASURES = ("accuracy", "precision", "recall", "f1")


def wilson(successes, total):
    """95% Wilson confidence interval for a proportion."""
    z, p = 1.96, successes / total
    centre, scale = p + z * z / (2 * total), 1 + z * z / total
    half = z * np.sqrt(p * (1 - p) / total + z * z / (4 * total * total))
    return max(0.0, float((centre - half) / scale)), min(1.0, float((centre + half) / scale))


def find_runs(folder):
    """The one completed run of each round, after checking that only the round number differs."""
    runs, settings = {}, {}
    for path in sorted(folder.glob("round*_*")):
        status = json.loads((path / "run.json").read_text())["status"] if (path / "run.json").exists() else "no run.json"
        if status != "completed":
            print(f"Ignored, not completed ({status}): {path.name}")
            continue
        config = tomllib.loads((path / "config.toml").read_text())
        number = config["experiment"].pop("round")
        if number in runs:
            sys.exit(f"Stopped: round {number} has two completed runs, {runs[number].name} and {path.name}. "
                     "Choosing between them could favour the better score.")
        runs[number], settings[number] = path, config
    if sorted(runs) != list(range(1, FOLDS + 1)):
        sys.exit(f"Stopped: expected rounds 1 to {FOLDS}, found {sorted(runs)}.")
    if any(config != settings[1] for config in settings.values()):
        sys.exit("Stopped: the rounds were trained with different settings.")
    return dict(sorted(runs.items())), settings[1]


def read_rounds(runs, part):
    return [json.loads((path / f"{part}_metrics.json").read_text()) for path in runs.values()]


def rounds_table(results):
    lines = ["| Round | Accuracy | Precision | Recall | F1 | ROC-AUC | Defects missed | False alarms |",
             "|---|---|---|---|---|---|---|---|"]
    values = np.array([[r["at_chosen_threshold"][m] for m in MEASURES] + [r["roc_auc"]] for r in results])
    for result, row in zip(results, values):
        c = result["at_chosen_threshold"]["confusion"]
        lines.append(f"| {result['round']} | " + " | ".join(f"{v:.3f}" for v in row)
                     + f" | {c['missed_defect']} of {result['defective']} | {c['false_alarm']} of {result['good']} |")
    mean, spread = values.mean(axis=0), values.std(axis=0, ddof=1)
    lines.append("| Mean ± SD | " + " | ".join(f"{m:.3f} ± {s:.3f}" for m, s in zip(mean, spread)) + " | | |")
    names = (*MEASURES, "roc_auc")
    return lines, {n: {"mean": float(m), "sd": float(s)} for n, m, s in zip(names, mean, spread)}


def combine_tests(runs, records):
    """Every test prediction, after checking that each test image appears once, in its own round."""
    rows = []
    for number, path in runs.items():
        with open(path / "test_predictions.csv", newline="") as file:
            found = [{"round": number, **row} for row in csv.DictReader(file)]
        if sorted(r["path"] for r in found) != sorted(r["path"] for r in select(records, number, "test")):
            sys.exit(f"Stopped: the tested images of round {number} do not match the split.")
        rows += found
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("experiment", type=Path, help="the folder that holds the five runs")
    folder = parser.parse_args().experiment

    runs, config = find_runs(folder)
    records = load_split(config["split"]["fingerprint"])
    print(f"Split {config['split']['fingerprint']} verified. {len(runs)} rounds, same settings.")
    tested = [number for number, path in runs.items() if (path / "test_metrics.json").exists()]
    if not tested:
        print("\nValidation results (optimistic, because these images chose the epoch and the threshold)")
        print("\n".join(rounds_table(read_rounds(runs, "validation"))[0]))
        print("\nRuns READY. No round has been tested yet.")
        return 0
    if len(tested) < len(runs):
        sys.exit(f"Stopped: only rounds {tested} have been tested. The result needs all {len(runs)}.")

    rows = combine_tests(runs, records)
    results = read_rounds(runs, "test")
    labels = np.array([r["label"] == "defective" for r in rows], dtype=float)
    flagged = np.array([r["prediction"] == "defective" for r in rows], dtype=float)
    pooled = scores(labels, flagged, 0.5)  # predictions already use each round's own threshold
    c = pooled["confusion"]
    if any(c[name] != sum(r["at_chosen_threshold"]["confusion"][name] for r in results) for name in c):
        sys.exit("Stopped: the saved predictions and the saved measures do not agree.")
    good, defective = int((labels == 0).sum()), int(labels.sum())
    recall, alarms = wilson(c["found_defect"], defective), wilson(c["false_alarm"], good)
    always = max(good, defective) / len(rows)
    types = {t: (sum(r["prediction"] == "defective" for r in rows if r["type"] == t), sum(r["type"] == t for r in rows))
             for t in sorted({r["type"] for r in rows if r["label"] == "defective"})}
    wrong = [r for r in rows if r["prediction"] != ("defective" if r["label"] == "defective" else "good")]
    table, spread = rounds_table(results)

    report = [f"# Test result of all {len(runs)} rounds: {config['experiment']['name']}", "",
              f"Protocol B: {PROTOCOL}. Not comparable with published MVTec AD benchmark results.",
              f"Split fingerprint: {config['split']['fingerprint']}", "",
              f"## All {len(rows)} test images together (main result)", "",
              "| Measure | Result | 95% interval |", "|---|---|---|",
              f"| Defects found (recall) | {c['found_defect']} of {defective} = {pooled['recall']:.3f} | {recall[0]:.3f} to {recall[1]:.3f} |",
              f"| False alarms on good images | {c['false_alarm']} of {good} = {c['false_alarm'] / good:.3f} | {alarms[0]:.3f} to {alarms[1]:.3f} |",
              f"| Precision | {pooled['precision']:.3f} | |", f"| F1 | {pooled['f1']:.3f} | |",
              f"| Accuracy | {pooled['accuracy']:.3f} (always guessing the larger class: {always:.3f}) | |", "",
              "## Each round", "", *table, "",
              "## Defects found by type", "", "| Type | Found |", "|---|---|",
              *[f"| {name} | {found} of {total} |" for name, (found, total) in types.items()], "",
              "## Wrong predictions", "",
              *([f"- Round {r['round']}: {r['path']}, probability of a defect {float(r['probability_defective']):.3f}" for r in wrong] or ["None"]), "",
              "The intervals treat images as independent. The five models share most of their training images,",
              "so the intervals and the spread between rounds are approximate."]
    output = folder / "summary"
    output.mkdir(exist_ok=True)
    (output / "test_summary.md").write_text("\n".join(report) + "\n")
    summary = {"protocol": f"B: {PROTOCOL}. Not the official MVTec AD protocol.",
               "split_fingerprint": config["split"]["fingerprint"], "runs": {n: p.name for n, p in runs.items()},
               "pooled": {k: v for k, v in pooled.items() if k != "threshold"},
               "recall_95_interval": recall, "false_alarm_rate_95_interval": alarms, "rounds": spread,
               "defects_found_by_type": {name: f"{found} of {total}" for name, (found, total) in types.items()}}
    (output / "test_summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    with open(output / "test_predictions.csv", "w", newline="") as file:
        writer = csv.DictWriter(file, rows[0], lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    draw_confusion({"at_chosen_threshold": pooled, "part": "test", "round": f"1 to {len(runs)}"}, output / "test_confusion.png")
    print("\n" + "\n".join(report) + f"\n\nSaved to {output}\nSummary FINISHED.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
