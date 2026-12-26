"""Compare Grad-CAM heatmaps of the five tested models with the ground-truth defect masks.

    python analysis/gradcam_masks.py --check     check the inputs; makes no heatmap and saves nothing
    python analysis/gradcam_masks.py             run the analysis

This is an additional analysis, separate from the classification experiment. Nothing is trained, and models, split
and test results are only read. Grad-CAM shows which areas raised the 'defective' score, on a coarse grid of 7 x 7
cells. It is not a segmentation of the defect.
"""
import argparse
import csv
import json
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch
from matplotlib.colors import to_rgb
from PIL import Image
from torch.nn import functional as F

PROJECT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT / "training"))

from dataset import CATEGORY, HazelnutImages, load_split, select, sha256  # noqa: E402
from metrics import BLUE, INK  # noqa: E402
from summarise import combine_tests, find_runs, wilson  # noqa: E402
from checkpoint import build_model, grad_cam, normalise, pick_device  # noqa: E402

EXPERIMENT = PROJECT / "results" / "mobilenet_v2_pilot"
OUTPUT = PROJECT / "results" / "gradcam_analysis"
CELL = 32             # one heatmap cell covers 32 x 32 input pixels in MobileNetV2
HEAT_THRESHOLD = 0.5  # the 'hot area' is everything above half of the strongest heat
TOLERANCE = 0.01      # largest accepted difference from the saved test probabilities
MEASURES = ("cell_hit", "centre_hit", "heat_share", "iou")


def read_mask(record):
    path = CATEGORY / "ground_truth" / record["type"] / f"{Path(record['path']).stem}_mask.png"
    with Image.open(path) as image:
        return np.asarray(image.convert("L")) > 0


def enlarge(heatmap, shape):
    return F.interpolate(heatmap[None, None], size=shape, mode="bilinear", align_corners=False)[0, 0].numpy()


def overlap(heat, mask):
    """Intersection over union of the hot area and the mask."""
    hot = heat >= HEAT_THRESHOLD * heat.max()
    return float((hot & mask).sum() / (hot | mask).sum())


def compare(heatmap, mask):
    """Agreement of one heatmap with one mask, at the full resolution of the mask."""
    heat = enlarge(heatmap, mask.shape)
    centres = heatmap[CELL // 2::CELL, CELL // 2::CELL]
    row, column = divmod(int(centres.argmax()), centres.shape[1])
    height, width = mask.shape[0] / centres.shape[0], mask.shape[1] / centres.shape[1]
    cell = mask[round(row * height):round((row + 1) * height), round(column * width):round((column + 1) * width)]
    return {"cell_hit": bool(cell.any()),
            "centre_hit": bool(mask[int((row + 0.5) * height), int((column + 0.5) * width)]),
            "heat_share": float(heat[mask].sum() / heat.sum()),
            "iou": overlap(heat, mask)}


def best_possible_iou(mask, grid):
    """IoU of a perfect heatmap on the same coarse grid: the mask itself, averaged over each cell."""
    coarse = F.adaptive_avg_pool2d(torch.tensor(mask, dtype=torch.float32)[None], grid)[0]
    return overlap(enlarge(coarse, mask.shape), mask)


def analyse_round(number, folder, records, saved, device):
    """Heatmaps and measures for the test images of one round, made by the model that never saw them."""
    checkpoint = torch.load(folder / "best_model.pt", map_location="cpu", weights_only=True)
    if checkpoint["round"] != number:
        sys.exit(f"Stopped: {folder.name} holds the model of round {checkpoint['round']}.")
    model = build_model()
    model.load_state_dict(checkpoint["state_dict"])
    model.to(device).eval()
    images = HazelnutImages(select(records, number, "test"), checkpoint["image_size"])
    rows = []
    for record, picture in zip(images.records, images.images):
        image = normalise(picture[None])[0]
        with torch.no_grad():
            probability = float(torch.sigmoid(model(image[None].to(device))))
        if abs(probability - float(saved[record["path"]]["probability_defective"])) > TOLERANCE:
            sys.exit(f"Stopped: the prediction for {record['path']} differs from the saved test result.")
        heatmap = grad_cam(model, image, device)
        rows.append({"round": number, "path": record["path"], "type": record["type"], "label": record["label"],
                     "probability_defective": probability, "prediction": saved[record["path"]]["prediction"],
                     "empty": not bool(heatmap.max() > 0), "picture": picture, "heatmap": heatmap,
                     "mask": read_mask(record) if record["label"] == "defective" else None})
    defective = [r for r in rows if r["mask"] is not None]
    nothing = dict.fromkeys(MEASURES, 0.0)
    for r in defective:
        # An empty heatmap points nowhere, so it counts as a miss.
        r.update(nothing if r["empty"] else compare(r["heatmap"], r["mask"]))
        # Comparison value: the same heatmap against the masks of the other defective images of this round.
        others = [nothing if r["empty"] else compare(r["heatmap"], o["mask"]) for o in defective if o is not r]
        r.update({f"other_{m}": float(np.mean([o[m] for o in others])) for m in MEASURES})
        r["defect_area"] = float(r["mask"].mean())
        r["best_possible_iou"] = best_possible_iou(r["mask"], checkpoint["image_size"] // CELL)
    return rows


# ---------------------------------------------------------------- report

def summarise(rows):
    hits = sum(r["cell_hit"] for r in rows)
    result = {"images": len(rows), "cell_hits": hits, "cell_hit_95_interval": wilson(hits, len(rows))}
    for name in (*MEASURES, *(f"other_{m}" for m in MEASURES), "defect_area", "best_possible_iou"):
        result[name] = float(np.mean([r[name] for r in rows]))
    return result


def table(groups, title):
    lines = [f"| {title} | Strongest cell touches defect | Cell centre on defect | Heat on defect | IoU |", "|---|---|---|---|---|"]
    for name, s in groups.items():
        lines.append(f"| {name} | {s['cell_hits']} of {s['images']} ({s['cell_hit']:.0%}) | {s['centre_hit']:.0%} "
                     f"| {s['heat_share']:.1%} | {s['iou']:.3f} |")
    return lines


def write_report(rows, runs, fingerprint, device):
    defective = [r for r in rows if r["mask"] is not None]
    good = [r for r in rows if r["mask"] is None]
    total = summarise(defective)
    rounds = {f"{n}": summarise([r for r in defective if r["round"] == n]) for n in runs}
    types = {t: summarise([r for r in defective if r["type"] == t]) for t in sorted({r["type"] for r in defective})}
    low, high = total["cell_hit_95_interval"]
    misses = [r for r in defective if not r["cell_hit"]]
    supported = low > total["other_cell_hit"] and total["heat_share"] > total["other_heat_share"]
    lines = ["# Grad-CAM compared with the defect masks", "",
             "Additional analysis of the five tested MobileNetV2 models. It does not change the classification result.",
             f"Split fingerprint: {fingerprint}", "",
             f"## All {len(defective)} defective test images", "",
             "| Measure | Own mask | Masks of other images |", "|---|---|---|",
             f"| Strongest cell touches the defect | {total['cell_hits']} of {total['images']} = {total['cell_hit']:.1%} "
             f"(95% interval {low:.1%} to {high:.1%}) | {total['other_cell_hit']:.1%} |",
             f"| Centre of the strongest cell is on the defect | {total['centre_hit']:.1%} | {total['other_centre_hit']:.1%} |",
             f"| Share of the heat on the defect | {total['heat_share']:.1%} | {total['other_heat_share']:.1%} |",
             f"| IoU of the hot area and the mask | {total['iou']:.3f} | {total['other_iou']:.3f} |", "",
             f"On average, a defect covers {total['defect_area']:.1%} of the picture, so evenly spread heat would put that share on it.",
             f"A perfect heatmap on this coarse grid would reach a mean IoU of {total['best_possible_iou']:.3f}.", "",
             "Rule set before the analysis: 'the models respond near the defect' is supported only if the interval for the",
             "strongest cell lies above the value for other masks, and more heat falls on the image's own mask.",
             f"**Result: {'supported' if supported else 'not supported'}.**", "",
             "## Each round", "", *table(rounds, "Round"), "", "## Each defect type", "", *table(types, "Type"), "",
             "## Defective images where the strongest cell misses the defect", "",
             *([f"- Round {r['round']}: {r['path']}, heat on defect {r['heat_share']:.1%}, IoU {r['iou']:.3f}"
                f"{', empty heatmap' if r['empty'] else ''}" for r in misses] or ["None"]), "",
             "## Good images", "",
             f"{len(good)} good images have no mask, so nothing is measured on them. Empty heatmaps: {sum(r['empty'] for r in good)}.",
             "An empty heatmap means that no area raised the 'defective' score. Every other heatmap is scaled to its own",
             "maximum, so strong colour on a good image does not mean that the model saw a defect.", "",
             "## What this can and cannot show", "",
             "Grad-CAM shows which areas raised the 'defective' score. Each cell covers 1/7 of the picture's width and",
             "height, so the heatmap can support 'the model responds near the defect', never an exact outline.",
             "It is not a segmentation, and these numbers must not be compared with segmentation results."]
    (OUTPUT / "gradcam_summary.md").write_text("\n".join(lines) + "\n")
    summary = {"analysis": "Grad-CAM against ground-truth masks. Additional to protocol B, not a segmentation result.",
               "split_fingerprint": fingerprint, "device": device.type, "heat_threshold": HEAT_THRESHOLD,
               "models_sha256": {n: sha256(path / "best_model.pt") for n, path in runs.items()},
               "responds_near_defect_supported": supported, "all": total, "rounds": rounds, "types": types}
    (OUTPUT / "gradcam_summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    columns = [k for k in defective[0] if k not in ("picture", "heatmap", "mask")]
    with open(OUTPUT / "gradcam_per_image.csv", "w", newline="") as file:
        writer = csv.DictWriter(file, columns, restval="", extrasaction="ignore", lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    return lines


# ---------------------------------------------------------------- figures

def draw_pair(axes, row):
    """The photo and the same photo with heat in blue. The white line is the ground-truth mask, not a prediction."""
    size = row["picture"].shape[-1]
    colour = np.zeros((size, size, 4))
    colour[..., :3] = to_rgb(BLUE)
    colour[..., 3] = 0.8 * row["heatmap"].numpy()
    for axis in axes:
        axis.imshow(row["picture"].permute(1, 2, 0).numpy())
        if row["mask"] is not None:
            mask = Image.fromarray(row["mask"]).convert("L").resize((size, size), Image.Resampling.BOX)
            axis.contour(np.asarray(mask), levels=[64], colors="white", linewidths=1)
        axis.axis("off")
    axes[1].imshow(colour)
    if row["mask"] is None:
        verdict = f"good, P(defect) {row['probability_defective']:.2f}" + (", empty heatmap" if row["empty"] else "")
    else:
        verdict = f"{'HIT' if row['cell_hit'] else 'MISS'}, heat on defect {row['heat_share']:.0%}, IoU {row['iou']:.2f}"
    axes[0].set_title(f"{row['path'].removeprefix('test/').removesuffix('.png')} (round {row['round']})\n{verdict}",
                      loc="left", fontsize=8, color=INK)


def draw_sheet(rows, title, output, pairs_per_line):
    lines = -(-len(rows) // pairs_per_line)
    figure, axes = plt.subplots(lines, 2 * pairs_per_line, figsize=(3.4 * pairs_per_line, 2.05 * lines + 0.7),
                                facecolor="white", layout="constrained", squeeze=False)
    for axis in axes.flat:
        axis.axis("off")
    for index, row in enumerate(rows):
        line, place = divmod(index, pairs_per_line)
        draw_pair(axes[line, 2 * place:2 * place + 2], row)
    figure.suptitle(f"{title}\nBlue: Grad-CAM heat, scaled per image. White line: ground-truth defect mask.",
                    x=0.01, ha="left", fontsize=10, color=INK)
    figure.savefig(output, dpi=130)
    plt.close(figure)


def draw_examples(rows):
    """Chosen by rule, not by hand: for each defect type the highest IoU among hits, and the lowest among misses."""
    defective = [r for r in rows if r["mask"] is not None]
    best, worst = [], []
    for name in sorted({r["type"] for r in defective}):
        ranked = sorted((r for r in defective if r["type"] == name), key=lambda r: r["iou"])
        best += [r for r in ranked if r["cell_hit"]][-2:][::-1]
        worst += ([r for r in ranked if not r["cell_hit"]] or ranked)[:2]
    if best:
        draw_sheet(best, "Best agreement: the two closest matches of each defect type", OUTPUT / "examples_successful.png", 2)
    draw_sheet(worst, "Weakest agreement: two of each defect type, misses first",
               OUTPUT / "examples_unsuccessful.png", 2)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--experiment", type=Path, default=EXPERIMENT, help="the folder with the five tested runs")
    parser.add_argument("--device", choices=["mps", "cpu"], default="mps")
    parser.add_argument("--check", action="store_true", help="check the inputs without making heatmaps or saving")
    args = parser.parse_args()

    runs, config = find_runs(args.experiment)
    fingerprint = config["split"]["fingerprint"]
    records = load_split(fingerprint)
    untested = [n for n, path in runs.items() if not (path / "test_metrics.json").exists()]
    if untested:
        sys.exit(f"Stopped: rounds {untested} have not been tested, so their test images stay closed.")
    saved = {row["path"]: row for row in combine_tests(runs, records)}
    print(f"Split {fingerprint} verified. {len(runs)} tested models, {len(saved)} test images.")
    if args.check:
        masks = [read_mask(r) for r in records if r["label"] == "defective"]
        ok = all(m.any() for m in masks) and all((path / "best_model.pt").exists() for path in runs.values())
        print(f"Masks: {len(masks)} read, the average defect covers {np.mean([m.mean() for m in masks]):.1%} of the picture")
        print(f"\nCheck {'PASSED' if ok else 'FAILED'}. No heatmap was made and nothing was saved.")
        return 0 if ok else 1

    device = pick_device(args.device)
    OUTPUT.mkdir(parents=True, exist_ok=True)
    rows = []
    for number, folder in runs.items():
        found = analyse_round(number, folder, records, saved, device)
        draw_sheet(sorted(found, key=lambda r: (r["mask"] is None, r["path"])),
                   f"Every test image of round {number}", OUTPUT / f"round{number}_all.png", 4)
        rows += found
        print(f"Round {number}: {len(found)} heatmaps, predictions match the saved test result")
    draw_examples(rows)
    print("\n" + "\n".join(write_report(rows, runs, fingerprint, device)))
    print(f"\nSaved to {OUTPUT}\nGrad-CAM analysis FINISHED. No model or test result was changed.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
