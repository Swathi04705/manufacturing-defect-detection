"""Can the classifier find a type of defect that it never saw in training?

    python experiments/unseen_defects.py check      show the plan and sample counts; trains and saves nothing
    python experiments/unseen_defects.py train      train the 20 models (4 hidden types x 5 rounds)
    python experiments/unseen_defects.py test       test each model once, after all 20 are trained
    python experiments/unseen_defects.py summary    combine the results and apply the rule set beforehand

Each run repeats one round of the finished five-fold experiment with the same split, settings and seed. The only
difference is that every image of one defect type is left out of training and validation. The five-fold experiment
is only read. This is protocol B (supervised), not the official MVTec AD protocol.
"""
import argparse
import contextlib
import csv
import json
import sys
import time
import tomllib
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch
from torch.utils.data import DataLoader

PROJECT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT / "training"))

from dataset import FOLDS, Augment, HazelnutImages, load_split, select  # noqa: E402
from metrics import BLUE, INK, MUTED, ORANGE, choose_threshold, draw_history, roc_auc, save_evaluation, tidy  # noqa: E402
from model import make_loss, predict_logits  # noqa: E402
from summarise import combine_tests, find_runs, wilson  # noqa: E402
from train import DEFAULT_CONFIG, RESULTS, fit, read_settings, set_seeds  # noqa: E402
from checkpoint import build_model, pick_device  # noqa: E402

PROTOCOL = "B: supervised, one defect type hidden. Not the official MVTec AD protocol."
MOST_MISSES, MOST_FALSE_ALARMS = 1, 2  # limits for 'generalises well', set before any training


def split_parts(records, round_number, hidden):
    """The usual parts of a round, without the hidden type in training and validation."""
    parts = {part: [r for r in select(records, round_number, part) if part == "test" or r["type"] != hidden]
             for part in ("train", "validation", "test")}
    tested = {r["path"] for r in parts["test"]}
    for part in ("train", "validation"):
        if any(r["type"] == hidden or r["path"] in tested for r in parts[part]):
            sys.exit(f"Stopped: a '{hidden}' or test image reached the {part} part of round {round_number}.")
    return parts


def run_status(folder):
    path = folder / "run.json"
    return json.loads(path.read_text())["status"] if path.exists() else "not trained"


def show_plan(plan, records):
    print("\nHidden   Round   Training          Validation        Test")
    for hidden, number, _ in plan:
        cells = []
        for part, members in split_parts(records, number, hidden).items():
            defective = sum(r["label"] == "defective" for r in members)
            cells.append(f"{len(members) - defective} good + {defective}")
            if part == "test":
                cells[-1] += f" defective, {sum(r['type'] == hidden for r in members)} of them hidden"
        print(f"{hidden:<9}{number:<8}{cells[0]:<18}{cells[1]:<18}{cells[2]}")


def train_run(records, hidden, number, folder, config_path, device):
    """The same steps as training/train.py, for one round without the hidden type."""
    settings = read_settings(config_path, number)
    config = tomllib.loads(settings)
    data, seed = config["data"], config["experiment"]["seed"]
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "config.toml").write_text(settings)
    run = {"status": "started", "protocol": PROTOCOL, "hidden_type": hidden, "round": number,
           "started": time.strftime("%Y-%m-%d %H:%M:%S %Z"), "split_fingerprint": config["split"]["fingerprint"],
           "device": device.type}
    (folder / "run.json").write_text(json.dumps(run, indent=2) + "\n")

    set_seeds(seed)
    parts = split_parts(records, number, hidden)
    train = HazelnutImages(parts["train"], data["image_size"], Augment(**config["augmentation"]))
    validation = HazelnutImages(parts["validation"], data["image_size"])
    model = build_model(pretrained=True).to(device)
    loss_function, weight = make_loss(train.labels, device)
    loader = DataLoader(train, batch_size=data["batch_size"], shuffle=True,
                        generator=torch.Generator().manual_seed(seed))
    started = time.perf_counter()
    with open(folder / "training.log", "w") as log, contextlib.redirect_stdout(log):
        history, best = fit(model, loader, validation, loss_function, config, device, folder)

    model.load_state_dict(best["state"])
    probabilities = torch.sigmoid(predict_logits(model, validation, device, data["batch_size"]))
    threshold = choose_threshold(validation.labels, probabilities)
    torch.save({"architecture": "mobilenet_v2", "image_size": data["image_size"], "classes": ["normal", "defective"],
                "threshold": threshold, "round": number, "hidden_type": hidden, "epoch": best["epoch"],
                "split_fingerprint": config["split"]["fingerprint"], "state_dict": best["state"]}, folder / "best_model.pt")
    draw_history(history, best["epoch"], config["phase1"]["epochs"], 1 - float(validation.labels.mean()), number,
                 folder / "training_curves.png")
    result = save_evaluation(folder, "validation", number, parts["validation"], probabilities, threshold)
    run.update(status="completed", minutes=round((time.perf_counter() - started) / 60, 1), epochs_run=len(history),
               best_epoch=best["epoch"], threshold=threshold, defective_weight=weight,
               images={part: len(parts[part]) for part in ("train", "validation")})
    (folder / "run.json").write_text(json.dumps(run, indent=2) + "\n")
    return run, result["at_chosen_threshold"]


def train_all(plan, records, config_path, device):
    if any((folder / "test_metrics.json").exists() for *_, folder in plan):
        sys.exit("Stopped: testing has already started, so no model may be trained any more.")
    for index, (hidden, number, folder) in enumerate(plan, 1):
        name = f"{index:>2} of {len(plan)}  hidden {hidden:<6} round {number}"
        if run_status(folder) == "completed":
            print(f"{name}  already trained, kept")
            continue
        run, scores = train_run(records, hidden, number, folder, config_path, device)
        c = scores["confusion"]
        print(f"{name}  {run['minutes']} min, best epoch {run['best_epoch']:>2} of {run['epochs_run']}, validation: "
              f"missed {c['missed_defect']} of {c['missed_defect'] + c['found_defect']}, "
              f"false alarms {c['false_alarm']} of {c['false_alarm'] + c['true_good']}", flush=True)
        if device.type == "mps":
            torch.mps.empty_cache()
    print(f"\nTraining FINISHED. {len(plan)} models are ready. The test images were not used.")


def test_all(plan, records, device):
    missing = [f"{hidden} round {number}" for hidden, number, folder in plan if run_status(folder) != "completed"]
    if missing:
        sys.exit(f"Stopped: the test images stay closed until every model is trained. Missing: {', '.join(missing)}")
    for hidden, number, folder in plan:
        if (folder / "test_metrics.json").exists():
            print(f"Hidden {hidden:<6} round {number}: already tested, not repeated")
            continue
        saved = torch.load(folder / "best_model.pt", map_location="cpu", weights_only=True)
        if (saved["hidden_type"], saved["round"]) != (hidden, number):
            sys.exit(f"Stopped: {folder} holds a different model.")
        model = build_model()
        model.load_state_dict(saved["state_dict"])
        members = split_parts(records, number, hidden)["test"]
        logits = predict_logits(model.to(device), HazelnutImages(members, saved["image_size"]), device, 8)
        save_evaluation(folder, "test", number, members, torch.sigmoid(logits), saved["threshold"])
        print(f"Hidden {hidden:<6} round {number}: tested")
    print("\nTest FINISHED. Run the summary step to see the results.")


# ---------------------------------------------------------------- summary

def conclude(found, total, alarms, good):
    """The rule that was set before any training."""
    if total - found <= MOST_MISSES and alarms <= MOST_FALSE_ALARMS:
        return "generalises well"
    if wilson(found, total)[0] > wilson(alarms, good)[1]:
        return "generalises partly"
    return "not shown"


def read_type(hidden, folders, records, finished):
    """All test predictions of the five models that never saw one type, next to the finished models."""
    rows = []
    for number, folder in folders.items():
        with open(folder / "test_predictions.csv", newline="") as file:
            found = [{"hidden_type": hidden, "round": number, **row} for row in csv.DictReader(file)]
        if sorted(r["path"] for r in found) != sorted(r["path"] for r in select(records, number, "test")):
            sys.exit(f"Stopped: the tested images in {folder} do not match the split.")
        rows += found
    for r in rows:
        r["flagged"] = r["prediction"] == "defective"
        r["at_half"] = float(r["probability_defective"]) >= 0.5
        r["finished_model_prediction"] = finished[r["path"]]["prediction"]
    unseen = [r for r in rows if r["type"] == hidden]
    seen = [r for r in rows if r["label"] == "defective" and r["type"] != hidden]
    good = [r for r in rows if r["label"] != "defective"]
    areas = []
    for number in folders:
        pair = [r for r in unseen + good if r["round"] == number]
        areas.append(roc_auc([r["type"] == hidden for r in pair], [float(r["probability_defective"]) for r in pair]))
    found, alarms = sum(r["flagged"] for r in unseen), sum(r["flagged"] for r in good)
    return rows, {
        "unseen": len(unseen), "unseen_found": found, "unseen_95_interval": wilson(found, len(unseen)),
        "unseen_found_by_finished_models": sum(r["finished_model_prediction"] == "defective" for r in unseen),
        "seen": len(seen), "seen_found": sum(r["flagged"] for r in seen),
        "good": len(good), "false_alarms": alarms, "false_alarm_95_interval": wilson(alarms, len(good)),
        "unseen_found_at_0.5": sum(r["at_half"] for r in unseen), "false_alarms_at_0.5": sum(r["at_half"] for r in good),
        "roc_auc_unseen_against_good": {"mean": float(np.mean(areas)), "rounds": areas},
        "conclusion": conclude(found, len(unseen), alarms, len(good))}


def draw_summary(results, output):
    """Defects found and false alarms for each hidden type, with 95% intervals."""
    figure, axis = plt.subplots(figsize=(8, 0.8 * len(results) + 1.7), facecolor="white", layout="constrained")
    for line, s in enumerate(results.values()):
        for shift, colour, count, total, interval, label in (
                (0.13, BLUE, s["unseen_found"], s["unseen"], s["unseen_95_interval"], "Hidden-type defects found"),
                (-0.13, ORANGE, s["false_alarms"], s["good"], s["false_alarm_95_interval"], "False alarms on good images")):
            height = len(results) - 1 - line + shift
            axis.plot([100 * v for v in interval], [height] * 2, color=colour, linewidth=2, solid_capstyle="round")
            axis.plot(100 * count / total, height, "o", color=colour, markersize=9, markeredgecolor="white",
                      markeredgewidth=2, label=label if line == 0 else None)
            axis.annotate(f"{count} of {total}", (103, height), color=INK, fontsize=9, va="center", annotation_clip=False)
    tidy(axis)
    axis.grid(axis="y", visible=False)
    axis.grid(axis="x", color="#e7e7e7", linewidth=0.8)
    axis.set_yticks(range(len(results)), [f"{name} hidden" for name in reversed(results)], color=INK)
    axis.set_xlim(-2, 102)
    axis.set_ylim(-0.5, len(results) - 0.5)
    axis.set_xlabel("Share of images (%), with 95% interval", color=MUTED)
    axis.legend(frameon=False, fontsize=9, labelcolor=MUTED, ncols=2, loc="lower left", bbox_to_anchor=(0, 1))
    figure.suptitle("Finding a defect type that was never trained on", x=0.01, ha="left", color=INK, fontsize=12)
    figure.savefig(output, dpi=150)
    plt.close(figure)


def summary(plan, records, finished_runs, fingerprint, output):
    waiting = [f"{hidden} round {number}" for hidden, number, folder in plan if not (folder / "test_metrics.json").exists()]
    if waiting:
        sys.exit(f"Stopped: not tested yet: {', '.join(waiting)}")
    finished = {r["path"]: r for r in combine_tests(finished_runs, records)}
    rows, results = [], {}
    for hidden in dict.fromkeys(h for h, *_ in plan):
        found, results[hidden] = read_type(hidden, {n: f for h, n, f in plan if h == hidden}, records, finished)
        rows += found

    def share(count, total, interval):
        return f"{count} of {total} = {count / total:.1%} ({interval[0]:.1%} to {interval[1]:.1%})"

    missed = [r for r in rows if r["type"] == r["hidden_type"] and not r["flagged"]]
    alarms = [r for r in rows if r["label"] != "defective" and r["flagged"]]
    lines = ["# Finding defect types that were never trained on", "",
             f"Protocol {PROTOCOL}", f"Split fingerprint: {fingerprint}. Separate from the finished five-fold experiment.", "",
             "## Main result", "",
             "| Hidden type | Hidden-type defects found (95% interval) | False alarms on good images (95% interval) | Conclusion |",
             "|---|---|---|---|",
             *[f"| {name} | {share(s['unseen_found'], s['unseen'], s['unseen_95_interval'])} "
               f"| {share(s['false_alarms'], s['good'], s['false_alarm_95_interval'])} | **{s['conclusion']}** |"
               for name, s in results.items()], "",
             f"Rule set before training: 'generalises well' means at most {MOST_MISSES} missed and at most {MOST_FALSE_ALARMS} false alarms.",
             "'Generalises partly' means the interval for defects found lies fully above the one for false alarms.", "",
             "## Baselines", "",
             "| Hidden type | Same images, finished models that saw the type | New models on the types they did see |", "|---|---|---|",
             *[f"| {name} | {s['unseen_found_by_finished_models']} of {s['unseen']} | {s['seen_found']} of {s['seen']} |"
               for name, s in results.items()], "",
             "Always answering 'defective' would find every hidden defect, with a false alarm on every good image.", "",
             "## Other measures", "",
             "| Hidden type | Found at threshold 0.5 | False alarms at 0.5 | Mean ROC-AUC, hidden type against good |", "|---|---|---|---|",
             *[f"| {name} | {s['unseen_found_at_0.5']} of {s['unseen']} | {s['false_alarms_at_0.5']} of {s['good']} "
               f"| {s['roc_auc_unseen_against_good']['mean']:.3f} |" for name, s in results.items()], "",
             "## Hidden-type defects that were missed", "",
             *([f"- {r['path']} (round {r['round']}), probability of a defect {float(r['probability_defective']):.3f}" for r in missed] or ["None"]), "",
             "## False alarms", "",
             *([f"- {r['path']} ({r['hidden_type']} hidden, round {r['round']}), probability of a defect "
                f"{float(r['probability_defective']):.3f}" for r in alarms] or ["None"]), "",
             "## Limits", "",
             "- The four rows share the same good images, so they are not independent. Do not add them together.",
             "- Cracks, cuts and holes all show broken shell. Print looks different, so it is the hardest test.",
             "- The test images were already used in the five-fold experiment. The settings were locked before that test."]
    output = output / "summary"
    output.mkdir(exist_ok=True)
    (output / "unseen_summary.md").write_text("\n".join(lines) + "\n")
    (output / "unseen_summary.json").write_text(json.dumps(
        {"protocol": PROTOCOL, "split_fingerprint": fingerprint, "hidden_types": results}, indent=2) + "\n")
    with open(output / "unseen_predictions.csv", "w", newline="") as file:
        writer = csv.DictWriter(file, [k for k in rows[0] if k not in ("flagged", "at_half")], extrasaction="ignore",
                                lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    draw_summary(results, output / "unseen_summary.png")
    print("\n" + "\n".join(lines) + f"\n\nSaved to {output}\nSummary FINISHED.")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("step", choices=["check", "train", "test", "summary"])
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG, help="the locked settings file")
    parser.add_argument("--finished", type=Path, default=RESULTS / "mobilenet_v2_pilot", help="the five-fold experiment")
    parser.add_argument("--output", type=Path, default=RESULTS / "unseen_defects")
    parser.add_argument("--device", choices=["mps", "cpu"], default="mps")
    args = parser.parse_args()

    finished_runs, finished_config = find_runs(args.finished)
    config = tomllib.loads(args.config.read_text())
    config["experiment"].pop("round")
    if config != finished_config:
        sys.exit("Stopped: the settings file differs from the settings of the five-fold experiment.")
    fingerprint = config["split"]["fingerprint"]
    records = load_split(fingerprint)
    types = sorted({r["type"] for r in records if r["label"] == "defective"})
    plan = [(hidden, number, args.output / f"hidden_{hidden}" / f"round{number}")
            for hidden in types for number in range(1, FOLDS + 1)]
    print(f"Split {fingerprint} verified. Settings are the same as in the five-fold experiment.")

    if args.step == "check":
        show_plan(plan, records)
        done = sum(run_status(folder) == "completed" for *_, folder in plan)
        print(f"\nNo hidden-type image is in training or validation. Models trained so far: {done} of {len(plan)}.")
        print("Check PASSED. Nothing was trained or saved.")
    elif args.step == "train":
        train_all(plan, records, args.config, pick_device(args.device))
    elif args.step == "test":
        test_all(plan, records, pick_device(args.device))
    else:
        summary(plan, records, finished_runs, fingerprint, args.output)
    return 0


if __name__ == "__main__":
    sys.exit(main())
