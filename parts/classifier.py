"""MobileNetV2 on metal nut: the five-fold experiment and the unseen defect types (protocol B, supervised).

    python parts/classifier.py five_fold check      show the sample counts; trains and saves nothing
    python parts/classifier.py five_fold train      train the 5 models
    python parts/classifier.py five_fold test       test each model once, after all of them are trained
    python parts/classifier.py five_fold summary    combine the results and apply the rule set beforehand

'unseen' instead of 'five_fold' trains 20 models: each defect type is hidden in turn, in all five rounds. Its summary
also compares the classifier with PatchCore on the same photos. This is not the official MVTec AD protocol.
"""
import argparse
import contextlib
import csv
import json
import sys
import time
import tomllib

from products import PRODUCTS, PROJECT, PartImages, QuarterTurns, read_list  # first: it sets the import paths
import numpy as np
import torch
from torch.utils.data import DataLoader

from anomaly_detection import mcnemar
from checkpoint import build_model, pick_device
from hazelnut import FOLDS, verify
from metrics import choose_threshold, draw_confusion, draw_history, save_evaluation, scores
from model import make_loss, predict_logits
from patchcore import conclude
from summarise import combine_tests, read_rounds, rounds_table, wilson
from train import fit, read_settings, set_seeds
from unseen_defects import draw_summary, read_type, run_status, split_parts

PRODUCT = PRODUCTS["metal_nut"]
CONFIG = PROJECT / "configs" / "mobilenet_v2_metal_nut.toml"
LIMITS = {"five_fold": (4, 1), "unseen": (1, 1)}  # most defects missed and most false alarms for 'works well'
PATCHCORE_FALSE_ALARMS, SIGNIFICANCE = 2, 0.05    # for the comparison on unseen types
PROTOCOL = "B: supervised cross-validation on metal nut. Not the official MVTec AD protocol."


def load_split(fingerprint):
    records = [{**r, "fold": int(r["fold"]), "linked_to_test": r["linked_to_test"] == "True"}
               for r in read_list(PRODUCT.split_file, fingerprint)]
    verify(records)  # every test image is tested once, and no repeated part is divided
    return records


def parts_of(records, number, hidden):
    """Images for training, validation and testing in one round, without the hidden type where it must not be."""
    parts = split_parts(records, number, hidden)
    groups = [{r["group"] for r in members} for members in parts.values()]
    if any(a & b for i, a in enumerate(groups) for b in groups[i + 1:]):
        sys.exit(f"Stopped: photos of one part have two roles in round {number}.")
    return parts


def show_plan(plan, records):
    print("\nHidden    Round   Training            Validation          Test")
    for hidden, number, _ in plan:
        cells = []
        for part, members in parts_of(records, number, hidden).items():
            defective = sum(r["label"] == "defective" for r in members)
            cells.append(f"{len(members) - defective} good + {defective}")
        if hidden:
            cells[2] += f", {sum(r['type'] == hidden for r in parts_of(records, number, hidden)['test'])} of them hidden"
        print(f"{hidden or 'none':<10}{number:<8}{cells[0]:<20}{cells[1]:<20}{cells[2]}")


# ---------------------------------------------------------------- training and testing

def train_run(records, hidden, number, folder, device):
    """The same steps, network and settings as for hazelnut. Only the split and the augmentation differ."""
    settings = read_settings(CONFIG, number)
    config = tomllib.loads(settings)
    data, seed = config["data"], config["experiment"]["seed"]
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "config.toml").write_text(settings)
    run = {"status": "started", "protocol": PROTOCOL, "hidden_type": hidden, "round": number,
           "started": time.strftime("%Y-%m-%d %H:%M:%S %Z"), "split_fingerprint": config["split"]["fingerprint"],
           "device": device.type}
    (folder / "run.json").write_text(json.dumps(run, indent=2) + "\n")

    set_seeds(seed)
    parts = parts_of(records, number, hidden)
    train = PartImages(PRODUCT, parts["train"], data["image_size"], QuarterTurns(**config["augmentation"]))
    validation = PartImages(PRODUCT, parts["validation"], data["image_size"])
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
    torch.save({"architecture": "mobilenet_v2", "product": PRODUCT.name, "image_size": data["image_size"],
                "classes": ["normal", "defective"], "threshold": threshold, "round": number, "hidden_type": hidden,
                "epoch": best["epoch"], "split_fingerprint": config["split"]["fingerprint"],
                "state_dict": best["state"]}, folder / "best_model.pt")
    draw_history(history, best["epoch"], config["phase1"]["epochs"], 1 - float(validation.labels.mean()), number,
                 folder / "training_curves.png")
    result = save_evaluation(folder, "validation", number, parts["validation"], probabilities, threshold)
    run.update(status="completed", minutes=round((time.perf_counter() - started) / 60, 1), epochs_run=len(history),
               best_epoch=best["epoch"], threshold=threshold, defective_weight=weight,
               images={part: len(parts[part]) for part in ("train", "validation")})
    (folder / "run.json").write_text(json.dumps(run, indent=2) + "\n")
    return run, result["at_chosen_threshold"]["confusion"]


def label(hidden, number):
    return f"hidden {hidden}, round {number}" if hidden else f"round {number}"


def train_all(plan, records, device):
    if any((folder / "test_metrics.json").exists() for *_, folder in plan):
        sys.exit("Stopped: testing has already started, so no model may be trained any more.")
    for index, (hidden, number, folder) in enumerate(plan, 1):
        name = f"{index:>2} of {len(plan)}  {label(hidden, number):<24}"
        if run_status(folder) == "completed":
            print(f"{name}  already trained, kept")
            continue
        run, c = train_run(records, hidden, number, folder, device)
        print(f"{name}  {run['minutes']} min, best epoch {run['best_epoch']:>2} of {run['epochs_run']}, validation: "
              f"missed {c['missed_defect']} of {c['missed_defect'] + c['found_defect']}, "
              f"false alarms {c['false_alarm']} of {c['false_alarm'] + c['true_good']}", flush=True)
        if device.type == "mps":
            torch.mps.empty_cache()
    print(f"\nTraining FINISHED. {len(plan)} models are ready. The test images were not used.")


def test_all(plan, records, fingerprint, device):
    missing = [label(hidden, number) for hidden, number, folder in plan if run_status(folder) != "completed"]
    if missing:
        sys.exit(f"Stopped: the test images stay closed until every model is trained. Missing: {'; '.join(missing)}")
    for hidden, number, folder in plan:
        if (folder / "test_metrics.json").exists():
            print(f"{label(hidden, number)}: already tested, not repeated")
            continue
        saved = torch.load(folder / "best_model.pt", map_location="cpu", weights_only=True)
        if (saved["product"], saved["hidden_type"], saved["round"], saved["split_fingerprint"]) != (
                PRODUCT.name, hidden, number, fingerprint):
            sys.exit(f"Stopped: {folder} holds a different model.")
        model = build_model()
        model.load_state_dict(saved["state_dict"])
        members = parts_of(records, number, hidden)["test"]
        logits = predict_logits(model.to(device), PartImages(PRODUCT, members, saved["image_size"]), device, 8)
        save_evaluation(folder, "test", number, members, torch.sigmoid(logits), saved["threshold"])
        print(f"{label(hidden, number)}: tested")
    print("\nTest FINISHED. Run the summary step to see the results.")


# ---------------------------------------------------------------- summaries

def share(count, total):
    low, high = wilson(count, total)
    return f"{count} of {total} = {count / total:.1%} ({low:.1%} to {high:.1%})"


def save_report(folder, name, lines, results, rows, columns):
    folder.mkdir(exist_ok=True)
    (folder / f"{name}.md").write_text("\n".join(lines) + "\n")
    (folder / f"{name}.json").write_text(json.dumps(results, indent=2) + "\n")
    with open(folder / f"{name}_predictions.csv", "w", newline="") as file:
        writer = csv.DictWriter(file, columns, extrasaction="ignore", lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    print("\n" + "\n".join(lines) + f"\n\nSaved to {folder}\nSummary FINISHED.")


def summarise_five_fold(plan, records, fingerprint, output):
    runs = {number: folder for _, number, folder in plan}
    rows, results = combine_tests(runs, records), read_rounds(runs, "test")
    labels = np.array([r["label"] == "defective" for r in rows])
    pooled = scores(labels, np.array([r["prediction"] == "defective" for r in rows], dtype=float), 0.5)
    c, good, defective = pooled["confusion"], int((~labels).sum()), int(labels.sum())
    conclusion = conclude(c["found_defect"], defective, c["false_alarm"], good, *LIMITS["five_fold"])
    types = {kind: (sum(r["prediction"] == "defective" for r in rows if r["type"] == kind), total)
             for kind, total in PRODUCT.test.items() if kind != "good"}
    table, spread = rounds_table(results)
    wrong = [r for r in rows if r["prediction"] != r["label"]]
    lines = ["# Five-fold classifier on metal nut: MobileNetV2", "", f"Protocol {PROTOCOL}", f"Split fingerprint: {fingerprint}", "",
             f"## All {len(rows)} test images together (main result)", "", "| Measure | Result (95% interval) |", "|---|---|",
             f"| Defects found (recall) | {share(c['found_defect'], defective)} |",
             f"| False alarms on good images | {share(c['false_alarm'], good)} |",
             f"| Precision | {pooled['precision']:.3f} |", f"| F1 | {pooled['f1']:.3f} |",
             f"| Accuracy | {pooled['accuracy']:.3f} (always answering 'defective': {defective / len(rows):.3f}) |", "",
             f"Rule set beforehand: 'works well' means at most {LIMITS['five_fold'][0]} defects missed and {LIMITS['five_fold'][1]} false alarm. "
             "'Works partly' means the", "interval for defects found lies fully above the one for false alarms.",
             f"**Result: {conclusion}.**", "", "## Each round", "", *table, "",
             "A round has only 4 or 5 good test images, so its false alarm rate says little by itself.", "",
             "## Defects found by type", "", "| Type | Found |", "|---|---|",
             *[f"| {kind} | {found} of {total} |" for kind, (found, total) in types.items()], "", "## Wrong predictions", "",
             *([f"- Round {r['round']}: {r['path']}, probability of a defect {float(r['probability_defective']):.3f}" for r in wrong] or ["None"]), "",
             "The five models share most of their training images, so the intervals and the spread are approximate."]
    save_report(output, "five_fold_summary", lines, {
        "protocol": PROTOCOL, "split_fingerprint": fingerprint, "pooled": {k: v for k, v in pooled.items() if k != "threshold"},
        "recall_95_interval": wilson(c["found_defect"], defective), "false_alarm_rate_95_interval": wilson(c["false_alarm"], good),
        "conclusion": conclusion, "rounds": spread, "defects_found_by_type": types}, rows, list(rows[0]))
    draw_confusion({"at_chosen_threshold": pooled, "part": "test", "round": f"1 to {FOLDS}"}, output / "test_confusion.png")


def read_patchcore(records):
    """PatchCore's decisions, after checking that it scored exactly the same files."""
    path = PRODUCT.results / "patchcore" / "test_predictions.csv"
    if not path.exists():
        sys.exit("Stopped: PatchCore has not been tested yet, so there is nothing to compare with.")
    with open(path, newline="") as file:
        rows = list(csv.DictReader(file))
    if {(r["path"], r["sha256"]) for r in rows} != {(r["path"], r["sha256"]) for r in records if r["source"] == "test"}:
        sys.exit("Stopped: PatchCore and the classifier were not tested on the same files.")
    return {r["path"]: r["prediction"] == "defective" for r in rows}


def holm(values):
    """Holm correction: p-values that stay valid when several types are tested."""
    adjusted, highest = {}, 0.0
    for place, (name, p) in enumerate(sorted(values.items(), key=lambda item: item[1])):
        highest = max(highest, min(1.0, (len(values) - place) * p))
        adjusted[name] = highest
    return adjusted


def summarise_unseen(plan, records, fingerprint, output):
    finished_runs = {number: PRODUCT.results / "five_fold" / f"round{number}" for number in range(1, FOLDS + 1)}
    if not all((folder / "test_metrics.json").exists() for folder in finished_runs.values()):
        sys.exit("Stopped: the five-fold experiment must be tested first.")
    finished, other = {r["path"]: r for r in combine_tests(finished_runs, records)}, read_patchcore(records)
    good = [r["path"] for r in records if r["source"] == "test" and r["label"] == "good"]
    patchcore_alarms = sum(other[p] for p in good)
    rows, results, p_values = [], {}, {}
    for hidden in dict.fromkeys(h for h, *_ in plan):
        found, s = read_type(hidden, {n: f for h, n, f in plan if h == hidden}, records, finished)
        s["conclusion"] = conclude(s["unseen_found"], s["unseen"], s["false_alarms"], s["good"], *LIMITS["unseen"])
        unseen = [r for r in found if r["type"] == hidden]
        s["patchcore_found"] = sum(other[r["path"]] for r in unseen)
        p_values[hidden] = mcnemar([other[r["path"]] for r in unseen], [r["flagged"] for r in unseen])
        results[hidden] = s
        rows += [{**r, "patchcore_prediction": "defective" if other[r["path"]] else "good"} for r in found]
    adjusted = holm(p_values)
    for hidden, s in results.items():
        s["mcnemar_p"], s["mcnemar_p_holm"] = p_values[hidden], adjusted[hidden]
        s["patchcore_helps"] = bool(s["patchcore_found"] > s["unseen_found"] and adjusted[hidden] < SIGNIFICANCE
                                    and patchcore_alarms <= PATCHCORE_FALSE_ALARMS)
    missed = [r for r in rows if r["type"] == r["hidden_type"] and not r["flagged"]]
    alarms = [r for r in rows if r["label"] == "good" and r["flagged"]]
    lines = ["# Defect types that were never trained on: metal nut", "", f"Protocol {PROTOCOL}", f"Split fingerprint: {fingerprint}", "",
             "## Classifier with one type hidden", "",
             "| Hidden type | Hidden-type defects found (95% interval) | False alarms on good images (95% interval) | Conclusion |",
             "|---|---|---|---|",
             *[f"| {name} | {share(s['unseen_found'], s['unseen'])} | {share(s['false_alarms'], s['good'])} | **{s['conclusion']}** |"
               for name, s in results.items()], "",
             f"Rule set beforehand: 'works well' means at most {LIMITS['unseen'][0]} missed and {LIMITS['unseen'][1]} false alarm. 'Works partly' means the interval",
             "for defects found lies fully above the one for false alarms.", "",
             "## Next to PatchCore, on the same photos", "",
             "| Hidden type | PatchCore, good nuts only | Classifier, type hidden | p, Holm-corrected | PatchCore helps |", "|---|---|---|---|---|",
             *[f"| {name} | {s['patchcore_found']} of {s['unseen']} | {s['unseen_found']} of {s['unseen']} | {s['mcnemar_p_holm']:.4f} "
               f"| {'yes' if s['patchcore_helps'] else 'not shown'} |" for name, s in results.items()], "",
             f"PatchCore raised {patchcore_alarms} false alarms on the {len(good)} good images. Rule set beforehand: it helps with a type if it finds",
             f"significantly more of the same photos (exact McNemar test, corrected p below {SIGNIFICANCE}) with at most {PATCHCORE_FALSE_ALARMS} false alarms.",
             "The two methods learn from different images, so this is not a general ranking.", "",
             "## Baselines", "", "| Hidden type | Same photos, five-fold models that saw the type | New models on the types they did see |", "|---|---|---|",
             *[f"| {name} | {s['unseen_found_by_finished_models']} of {s['unseen']} | {s['seen_found']} of {s['seen']} |" for name, s in results.items()], "",
             "## Other measures", "", "| Hidden type | Found at threshold 0.5 | False alarms at 0.5 | Mean ROC-AUC, hidden type against good |", "|---|---|---|---|",
             *[f"| {name} | {s['unseen_found_at_0.5']} of {s['unseen']} | {s['false_alarms_at_0.5']} of {s['good']} "
               f"| {s['roc_auc_unseen_against_good']['mean']:.3f} |" for name, s in results.items()], "",
             "## Hidden-type defects that were missed", "",
             *([f"- {r['path']} (round {r['round']}), probability of a defect {float(r['probability_defective']):.3f}" for r in missed] or ["None"]), "",
             "## False alarms of the classifier", "",
             *([f"- {r['path']} ({r['hidden_type']} hidden, round {r['round']}), probability of a defect "
                f"{float(r['probability_defective']):.3f}" for r in alarms] or ["None"]), "",
             "## Limits", "",
             "- The four rows share the same good images, so they are not independent. Do not add them together.",
             "- PatchCore uses a larger network, so a difference cannot be credited to the method alone.",
             f"- Only {len(good)} good test images. One product and one camera setup."]
    keep = [k for k in rows[0] if k not in ("flagged", "at_half")]
    save_report(output, "unseen_summary", lines, {
        "protocol": PROTOCOL, "split_fingerprint": fingerprint, "patchcore_false_alarms": patchcore_alarms, "hidden_types": results}, rows, keep)
    draw_summary(results, output / "unseen_summary.png")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("experiment", choices=["five_fold", "unseen"])
    parser.add_argument("step", choices=["check", "train", "test", "summary"])
    parser.add_argument("--device", choices=["mps", "cpu"], default="mps")
    args = parser.parse_args()

    fingerprint = tomllib.loads(CONFIG.read_text())["split"]["fingerprint"]
    if fingerprint == "not approved yet":
        sys.exit(f"Stopped: the split has not been approved yet. Its fingerprint belongs in {CONFIG.name}.")
    records = load_split(fingerprint)
    hidden_types = [None] if args.experiment == "five_fold" else [kind for kind in PRODUCT.test if kind != "good"]
    output = PRODUCT.results / args.experiment
    plan = [(hidden, number, output / (f"hidden_{hidden}" if hidden else "") / f"round{number}")
            for hidden in hidden_types for number in range(1, FOLDS + 1)]
    print(f"Split {fingerprint} verified.")
    for *_, folder in plan:
        if run_status(folder) == "completed" and (folder / "config.toml").read_text() != read_settings(CONFIG, int(folder.name[5:])):
            sys.exit(f"Stopped: {folder} was trained with other settings.")

    if args.step == "check":
        show_plan(plan, records)
        done = sum(run_status(folder) == "completed" for *_, folder in plan)
        print(f"\nNo part has two roles in a round. Models trained so far: {done} of {len(plan)}.")
        print("Check PASSED. Nothing was trained or saved.")
    elif args.step == "train":
        train_all(plan, records, pick_device(args.device))
    elif args.step == "test":
        test_all(plan, records, fingerprint, pick_device(args.device))
    else:
        waiting = [label(hidden, number) for hidden, number, folder in plan if not (folder / "test_metrics.json").exists()]
        if waiting:
            sys.exit(f"Stopped: not tested yet: {'; '.join(waiting)}")
        (summarise_five_fold if args.experiment == "five_fold" else summarise_unseen)(plan, records, fingerprint, output / "summary")
    return 0


if __name__ == "__main__":
    sys.exit(main())
