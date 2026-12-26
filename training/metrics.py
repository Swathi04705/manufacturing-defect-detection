"""Evaluation measures, result files and figures. 'Defective' is the positive class."""
import csv
import json

import matplotlib

matplotlib.use("Agg")  # draws to files, without opening windows
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

BLUE, ORANGE, INK, MUTED, GRID = "#257de0", "#f47230", "#191919", "#666666", "#e7e7e7"
PROTOCOL = "supervised cross-validation"


def scores(labels, probabilities, threshold):
    """Accuracy, precision, recall, F1 and the confusion matrix at one threshold."""
    actual, predicted = np.asarray(labels) > 0.5, np.asarray(probabilities) >= threshold
    tp, fp = int((actual & predicted).sum()), int((~actual & predicted).sum())
    fn, tn = int((actual & ~predicted).sum()), int((~actual & ~predicted).sum())
    return {"threshold": float(threshold), "accuracy": (tp + tn) / len(actual),
            "precision": tp / (tp + fp) if tp + fp else 0.0,
            "recall": tp / (tp + fn) if tp + fn else 0.0,
            "f1": 2 * tp / (2 * tp + fp + fn) if tp + fp + fn else 0.0,
            "confusion": {"true_good": tn, "false_alarm": fp, "missed_defect": fn, "found_defect": tp}}


def roc_auc(labels, probabilities):
    """Chance that a random defective image scores higher than a random good one."""
    labels, probabilities = np.asarray(labels) > 0.5, np.asarray(probabilities)
    difference = probabilities[labels][:, None] - probabilities[~labels][None, :]
    return float(((difference > 0) + 0.5 * (difference == 0)).mean())


def choose_threshold(labels, probabilities):
    """Threshold with the best F1. If several are equal, the one in the widest gap between images.

    The edges 0 and 1 are included, so calling every image defective or every image good is also tried.
    """
    probabilities = np.asarray(probabilities, dtype=np.float64)
    edges = np.concatenate([[0.0], np.unique(probabilities), [1.0]])
    options = [((a + b) / 2, b - a) for a, b in zip(edges[:-1], edges[1:])]
    if edges[-2] == 1.0:  # a score of exactly 1 is only called good by a threshold just above 1
        options[-1] = (np.nextafter(1.0, 2.0), 0.0)
    return float(max((round(scores(labels, probabilities, cut)["f1"], 9), gap, cut) for cut, gap in options)[2])


def save_evaluation(folder, part, round_number, records, probabilities, threshold):
    """Write the measures, every single prediction and the confusion matrix for one part."""
    labels = np.array([r["label"] == "defective" for r in records], dtype=float)
    probabilities = np.asarray(probabilities, dtype=np.float64)
    result = {"protocol": f"B: {PROTOCOL}. Not the official MVTec AD protocol.",
              "round": round_number, "part": part, "images": len(records),
              "good": int((labels == 0).sum()), "defective": int(labels.sum()),
              "roc_auc": roc_auc(labels, probabilities),
              "at_chosen_threshold": scores(labels, probabilities, threshold),
              "at_0.5": scores(labels, probabilities, 0.5),
              "accuracy_of_always_guessing_the_larger_class": float(max(labels.mean(), 1 - labels.mean())),
              "defects_found_by_type": {}, "false_alarms_by_official_folder": {}}
    flagged = probabilities >= threshold
    for name, key, wanted in (("defects_found_by_type", "type", 1), ("false_alarms_by_official_folder", "source", 0)):
        for value in sorted({r[key] for r, y in zip(records, labels) if y == wanted}):
            members = [bool(f) for f, r, y in zip(flagged, records, labels) if r[key] == value and y == wanted]
            result[name][value] = f"{sum(members)} of {len(members)}"
    (folder / f"{part}_metrics.json").write_text(json.dumps(result, indent=2) + "\n")
    with open(folder / f"{part}_predictions.csv", "w", newline="") as file:
        writer = csv.writer(file, lineterminator="\n")
        writer.writerow(["path", "type", "source", "label", "probability_defective", "prediction"])
        for r, p, f in zip(records, probabilities, flagged):
            writer.writerow([r["path"], r["type"], r["source"], r["label"], f"{p:.6f}", "defective" if f else "good"])
    draw_confusion(result, folder / f"{part}_confusion.png")
    return result


def print_evaluation(result):
    chosen = result["at_chosen_threshold"]
    print(f"\n{result['part'].capitalize()} results, round {result['round']}: "
          f"{result['good']} good and {result['defective']} defective images")
    print(f"  Threshold {chosen['threshold']:.3f} (chosen on validation)")
    for name in ("accuracy", "precision", "recall", "f1"):
        print(f"  {name:<10}{chosen[name]:.3f}   (at threshold 0.5: {result['at_0.5'][name]:.3f})")
    print(f"  {'ROC-AUC':<10}{result['roc_auc']:.3f}")
    c = chosen["confusion"]
    print(f"  Defects found {c['found_defect']}, missed {c['missed_defect']}; "
          f"good images passed {c['true_good']}, false alarms {c['false_alarm']}")
    print(f"  Always guessing the larger class would give accuracy "
          f"{result['accuracy_of_always_guessing_the_larger_class']:.3f}")
    print(f"  Defects found by type: {result['defects_found_by_type']}")
    print(f"  False alarms by official folder: {result['false_alarms_by_official_folder']}")


# ---------------------------------------------------------------- figures

def tidy(axis):
    axis.grid(axis="y", color=GRID, linewidth=0.8)
    axis.set_axisbelow(True)
    axis.tick_params(colors=MUTED, length=0)
    for side in ("top", "right", "left"):
        axis.spines[side].set_visible(False)
    axis.spines["bottom"].set_color("#c2c2c2")


def draw_history(history, best_epoch, phase1_epochs, always_good, round_number, output):
    """Loss and accuracy for training and validation, side by side."""
    epochs = [h["epoch"] for h in history]
    figure, axes = plt.subplots(1, 2, figsize=(11, 4.4), facecolor="white", layout="constrained")
    for axis, measure, title in zip(axes, ("loss", "accuracy"), ("Weighted loss", "Accuracy at threshold 0.5")):
        for part, colour in (("train", BLUE), ("validation", ORANGE)):
            values = [h[f"{part}_{measure}"] for h in history]
            axis.plot(epochs, values, color=colour, linewidth=2, label=part.capitalize(),
                      marker="o" if len(epochs) == 1 else None)
            if part == "validation":
                axis.plot(best_epoch, values[best_epoch - 1], "o", color=colour, markersize=9,
                          markeredgecolor="white", markeredgewidth=2, label="Saved model")
        if measure == "accuracy":
            axis.axhline(always_good, color=MUTED, linewidth=1, linestyle=(0, (4, 3)),
                         label="Always guessing 'good' (validation)")
        if len(epochs) > phase1_epochs:
            axis.axvline(phase1_epochs + 0.5, color="#c2c2c2", linewidth=1)
            axis.annotate("fine-tuning starts", (phase1_epochs + 0.5, 1), xycoords=("data", "axes fraction"),
                          xytext=(4, -10), textcoords="offset points", color=MUTED, fontsize=8)
        tidy(axis)
        axis.set_title(title, loc="left", color=INK, fontsize=11, pad=12)
        axis.set_xlabel("Epoch", color=MUTED)
        axis.xaxis.get_major_locator().set_params(integer=True)
        if measure == "loss":
            axis.set_ylim(bottom=0)
        axis.legend(frameon=False, fontsize=8, labelcolor=MUTED)
    figure.suptitle(f"MobileNetV2 training, {PROTOCOL}, round {round_number}", x=0.01, ha="left", color=INK, fontsize=12)
    figure.savefig(output, dpi=150)
    plt.close(figure)


def draw_confusion(result, output):
    c = result["at_chosen_threshold"]["confusion"]
    table = np.array([[c["true_good"], c["false_alarm"]], [c["missed_defect"], c["found_defect"]]])
    share = table / table.sum(axis=1, keepdims=True).clip(1)
    ramp = matplotlib.colors.LinearSegmentedColormap.from_list("blue", ["#f4f8fe", "#84b9f3", "#1757ac"])
    figure, axis = plt.subplots(figsize=(5, 4.6), facecolor="white", layout="constrained")
    axis.pcolormesh(share[::-1], cmap=ramp, vmin=0, vmax=1, edgecolors="white", linewidth=3)
    names = [["passed", "false alarms"], ["missed", "found"]]
    for row in range(2):
        for column in range(2):
            ink = "white" if share[row, column] > 0.6 else INK
            axis.text(column + 0.5, 1.56 - row, str(table[row, column]), ha="center", va="center", fontsize=22, color=ink)
            axis.text(column + 0.5, 1.32 - row, names[row][column], ha="center", va="center", fontsize=9, color=ink)
    axis.set_xticks([0.5, 1.5], ["Good", "Defective"])
    axis.set_yticks([1.5, 0.5], ["Good", "Defective"])
    axis.set_xlabel("Predicted", color=MUTED)
    axis.set_ylabel("Actual", color=MUTED)
    axis.tick_params(colors=INK, length=0)
    for spine in axis.spines.values():
        spine.set_visible(False)
    axis.set_title(f"{result['part'].capitalize()} images, round {result['round']}\n{PROTOCOL}",
                   loc="left", color=INK, fontsize=11)
    figure.savefig(output, dpi=150)
    plt.close(figure)
