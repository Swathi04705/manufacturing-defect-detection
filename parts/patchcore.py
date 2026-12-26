"""PatchCore on metal nut and screw, following the official MVTec AD protocol (protocol A).

    python parts/patchcore.py check metal_nut      measure time and memory on some training photos; saves no result
    python parts/patchcore.py build metal_nut --approved FINGERPRINT
    python parts/patchcore.py test metal_nut       score the official test folder, once
    python parts/patchcore.py summary metal_nut    report the result and apply the rule set beforehand

The build step makes two memories. The benchmark memory holds patches of all good training images, prepared as in
the authors' code, and is used for AUROC and PRO. The decision memory holds patches of about 80% of them. The other
20% never enter it and only set the threshold. The method and its settings are those of the hazelnut experiment.
"""
import argparse
import csv
import json
import sys
import time

import matplotlib.pyplot as plt
import numpy as np
from PIL import Image

from products import PRODUCTS, PartImages, list_images, read_list, read_mask, sha256  # first: it sets the import paths
import torch
from anomaly_detection import (PRO_LIMIT, SETTINGS, PatchFeatures, anomaly_map, auroc_interval, choose_memory, describe,
                               farthest_points, patch_scores, pixel_auroc, region_overlap)
from checkpoint import MemoryMonitor, pick_device, synchronize
from matplotlib.colors import to_rgb
from metrics import BLUE, INK, MUTED, ORANGE, roc_auc, scores, tidy
from summarise import wilson

EXPECTED_FALSE_ALARMS = 5                                           # per cent, at most
PICTURES = {"benchmark": {"image_size": 256, "crop": 224},          # as in the authors' code
            "decision": {"image_size": 224, "crop": None}}          # the whole photo, so that no edge is lost
PROTOCOL = "A: official MVTec AD protocol. Only good training images are learned from."


def calibration_threshold(values):
    """The score at position 0.95 x (n + 1), rounded up. A new good image exceeds it in at most 5% of cases."""
    position = -(-(100 - EXPECTED_FALSE_ALARMS) * (len(values) + 1) // 100)
    if position > len(values):
        sys.exit(f"Stopped: {len(values)} calibration images are too few for this threshold.")
    return float(sorted(values)[position - 1]), position


def conclude(found, defective, alarms, good, most_missed, most_alarms):
    """The rule that was set before any image was opened."""
    if defective - found <= most_missed and alarms <= most_alarms:
        return "works well"
    return "works partly" if wilson(found, defective)[0] > wilson(alarms, good)[1] else "not shown"


# ---------------------------------------------------------------- steps

def check(product, args):
    device = pick_device(args.device)
    training = [r for r in list_images(product) if r["source"] == "train"]
    for r in training[:20]:
        r["sha256"] = sha256(product.folder / r["path"])
    sample, extract = PartImages(product, training[:20], **PICTURES["benchmark"]), PatchFeatures(device)
    extract(sample.images[0])
    with MemoryMonitor(device) as memory:
        started = time.perf_counter()
        features = describe(sample, extract)
        per_image = (time.perf_counter() - started) / len(sample)
        total, share = len(training) * features.shape[1], SETTINGS["memory_share"]
        points = torch.randn(total, SETTINGS["projection"]).to(device)
        synchronize(device)
        started = time.perf_counter()
        farthest_points(points, 100, torch.Generator().manual_seed(0))
        per_step = (time.perf_counter() - started) / 100
    minutes = (2 * len(training) * per_image + 1.64 * total * share * per_step) / 60  # the second memory costs 0.8 x 0.8
    print(f"Training: {len(training)} good images, {total:,} patches, {int(total * share):,} of them in the benchmark memory")
    print(f"Estimate for the build step: about {max(1, round(minutes))} minutes, "
          f"with {total * SETTINGS['dimensions'] * 4 / 1e9:.2f} GB for all patch descriptions")
    print(f"Memory in this check: {memory.summary()}")
    ok = bool(torch.isfinite(features).all())
    print(f"\nCheck {'PASSED' if ok else 'FAILED'}. Only training images were opened, and no result was saved.")
    return 0 if ok else 1


def build(product, args):
    folder = product.results / "patchcore"
    if (folder / "test_predictions.csv").exists():
        sys.exit("Stopped: the test folder has already been scored, so the memories and threshold stay as they are.")
    if not args.approved:
        sys.exit("Stopped: give the approved fingerprint of the calibration list with --approved.")
    records = [{**r, "label": "good"} for r in read_list(product.calibration_file, args.approved)]
    chosen = {use: [r for r in records if r["use"] == use] for use in ("memory", "calibration")}
    if {r["group"] for r in chosen["memory"]} & {r["group"] for r in chosen["calibration"]}:
        sys.exit("Stopped: photos of one part are in both the memory and the calibration images.")
    if len(records) != product.train_good or any(not r["path"].startswith("train/good/") for r in records):
        sys.exit("Stopped: the calibration list does not match the official training folder.")
    device = pick_device(args.device)
    folder.mkdir(parents=True, exist_ok=True)
    started, extract = time.perf_counter(), PatchFeatures(device)
    with MemoryMonitor(device) as monitor:
        print(f"Benchmark memory: {len(records)} good images")
        benchmark = choose_memory(describe(PartImages(product, records, **PICTURES["benchmark"]), extract), device)
        print(f"Decision memory: {len(chosen['memory'])} good images")
        decision = choose_memory(describe(PartImages(product, chosen["memory"], **PICTURES["decision"]), extract), device)
        on_device = decision.to(device)
        held_out = [float(patch_scores(extract(picture), on_device).max())
                    for picture in PartImages(product, chosen["calibration"], **PICTURES["decision"]).images]
    threshold, position = calibration_threshold(held_out)
    minutes = (time.perf_counter() - started) / 60
    torch.save({"benchmark": benchmark, "decision": decision, "threshold": threshold, "settings": SETTINGS,
                "pictures": PICTURES, "list_fingerprint": args.approved}, folder / "memory.pt")
    with open(folder / "calibration_scores.csv", "w", newline="") as file:
        writer = csv.writer(file, lineterminator="\n")
        writer.writerow(["path", "score"])
        writer.writerows([r["path"], repr(s)] for r, s in zip(chosen["calibration"], held_out))
    above = sum(s > threshold for s in held_out)
    (folder / "build.json").write_text(json.dumps(
        {"protocol": PROTOCOL, "method": "PatchCore, WideResNet-50", "settings": SETTINGS, "pictures": PICTURES,
         "list_fingerprint": args.approved, "images": {"benchmark": len(records), "decision": len(chosen["memory"]),
                                                       "calibration": len(held_out), "left_out": len(records) - sum(map(len, chosen.values()))},
         "patches": {"benchmark": len(benchmark), "decision": len(decision)}, "threshold": threshold,
         "threshold_position": position, "expected_false_alarm_rate": (len(held_out) + 1 - position) / (len(held_out) + 1),
         "minutes": round(minutes, 1), "device": device.type, "memory_use": monitor.summary()}, indent=2) + "\n")
    print(f"\nPatches kept: benchmark {len(benchmark):,}, decision {len(decision):,}")
    print(f"Threshold: {threshold:.4f}, the score at position {position} of {len(held_out)} calibration images; {above} lie above it")
    print(f"Expected false alarms on new good images: {(len(held_out) + 1 - position) / (len(held_out) + 1):.1%}")
    print(f"Time: {minutes:.1f} minutes. {monitor.summary()}\n\nBuild FINISHED. The test images were not opened.")
    return 0


def test(product, args):
    folder = product.results / "patchcore"
    if not (folder / "memory.pt").exists():
        sys.exit("Stopped: run the build step first.")
    if (folder / "test_predictions.csv").exists():
        sys.exit("Stopped: the test folder has already been scored. It is scored only once.")
    saved = torch.load(folder / "memory.pt", map_location="cpu", weights_only=True)
    if saved["settings"] != SETTINGS or saved["pictures"] != PICTURES:
        sys.exit("Stopped: the settings have changed since the build step.")
    known = {r["path"]: r["sha256"] for r in json.loads((product.results / "inventory.json").read_text())["images"]}
    records = [{**r, "sha256": known[r["path"]]} for r in list_images(product) if r["source"] == "test"]
    if len(records) != sum(product.test.values()):
        sys.exit("Stopped: these are not all official test images.")
    device = pick_device(args.device)
    extract, results, maps = PatchFeatures(device), {}, {}
    for name, picture in PICTURES.items():
        memory = saved[name].to(device)
        values = [patch_scores(extract(p), memory) for p in PartImages(product, records, **picture).images]
        results[name], maps[name] = [float(v.max()) for v in values], np.stack([anomaly_map(v) for v in values])
    np.savez_compressed(folder / "anomaly_maps.npz", **maps)
    with open(folder / "test_predictions.csv", "w", newline="") as file:
        writer = csv.writer(file, lineterminator="\n")
        writer.writerow(["path", "type", "label", "sha256", "benchmark_score", "decision_score", "prediction"])
        for r, first, second in zip(records, results["benchmark"], results["decision"]):
            writer.writerow([r["path"], r["type"], r["label"], r["sha256"], repr(first), repr(second),
                             "defective" if second > saved["threshold"] else "good"])
    print(f"Test FINISHED. {len(records)} official test images were scored once. Run the summary step to see the result.")
    return 0


# ---------------------------------------------------------------- summary

def small_mask(product, record, image_size, crop):
    """The ground-truth mask, resized and cropped like the photo."""
    mask = Image.fromarray(read_mask(product, record).astype(np.float32))
    share = np.asarray(mask.resize((image_size, image_size), Image.Resampling.BOX))
    mask = share >= 0.5 if (share >= 0.5).any() else share > 0
    edge = (image_size - crop) // 2 if crop else 0
    return mask[edge:image_size - edge, edge:image_size - edge]


def draw_scores(product, rows, calibration, threshold, output):
    """Every photo as one dot, by type, with the threshold."""
    groups = [("calibration, good", calibration)] + [
        ("test, good" if kind == "good" else kind.replace("_", " "), [r["score"] for r in rows if r["type"] == kind])
        for kind in product.test]
    figure, axis = plt.subplots(figsize=(8, 0.55 * len(groups) + 1.5), facecolor="white", layout="constrained")
    generator = np.random.default_rng(0)
    for line, (_, values) in enumerate(reversed(groups)):
        values = np.asarray(values)
        height = line + generator.uniform(-0.22, 0.22, len(values))
        for flagged, colour in ((False, BLUE), (True, ORANGE)):
            some = (values > threshold) == flagged
            axis.plot(values[some], height[some], "o", color=colour, markersize=6, alpha=0.8, markeredgecolor="white",
                      markeredgewidth=0.6, label=("Called defective" if flagged else "Called good") if line == 0 else None)
    axis.axvline(threshold, color=INK, linewidth=1, linestyle=(0, (4, 3)), label="Threshold, from calibration images")
    tidy(axis)
    axis.grid(visible=False)
    axis.set_yticks(range(len(groups)), [name for name, _ in reversed(groups)], color=INK)
    axis.set_xlabel("Anomaly score, decision memory", color=MUTED)
    axis.legend(frameon=False, fontsize=9, labelcolor=MUTED, ncols=3, loc="lower left", bbox_to_anchor=(0, 1))
    figure.suptitle(f"PatchCore scores of the official {product.title} test images", x=0.01, ha="left", color=INK, fontsize=12)
    figure.savefig(output, dpi=150)
    plt.close(figure)


def draw_maps(product, rows, maps, output):
    """For each type the photo with the highest and the lowest score. All maps share one colour scale."""
    chosen = []
    for kind in product.test:
        ranked = sorted((r["score"], i) for i, r in enumerate(rows) if r["type"] == kind)
        chosen += [(ranked[-1][1], "highest"), (ranked[0][1], "lowest")]
    low, high = np.median(maps[[r["type"] == "good" for r in rows]]), np.percentile(maps, 99.9)
    figure, axes = plt.subplots(len(chosen) // 2, 4, figsize=(7.2, 1.03 * len(chosen) + 0.7), facecolor="white", layout="constrained")
    for place, (index, which) in enumerate(chosen):
        row, pair = rows[index], axes[place // 2, 2 * (place % 2):2 * (place % 2) + 2]
        picture = PartImages(product, [row], **PICTURES["decision"]).images[0].permute(1, 2, 0).numpy()
        colour = np.zeros((*picture.shape[:2], 4))
        colour[..., :3] = to_rgb(BLUE)
        colour[..., 3] = 0.85 * np.clip((maps[index] - low) / (high - low), 0, 1)
        for axis in pair:
            axis.imshow(picture)
            if row["label"] == "defective":
                axis.contour(small_mask(product, row, **PICTURES["decision"]).astype(float), levels=[0.5], colors=ORANGE, linewidths=1)
            axis.axis("off")
        pair[1].imshow(colour)
        pair[0].set_title(f"{row['path'].removeprefix('test/').removesuffix('.png')}\n{which} score {row['score']:.3g}, "
                          f"called {row['prediction']}", loc="left", fontsize=7, color=INK)
    figure.suptitle("Highest and lowest anomaly score of each type\nBlue: anomaly map, same scale everywhere. "
                    "Orange line: ground-truth mask.", x=0.01, ha="left", fontsize=10, color=INK)
    figure.savefig(output, dpi=130)
    plt.close(figure)


def summary(product, args):
    folder = product.results / "patchcore"
    if not (folder / "test_predictions.csv").exists():
        sys.exit("Stopped: run the test step first.")
    built = json.loads((folder / "build.json").read_text())
    with open(folder / "test_predictions.csv", newline="") as file:
        rows = [{**r, "score": float(r["decision_score"])} for r in csv.DictReader(file)]
    if [r["path"] for r in rows] != [r["path"] for r in list_images(product) if r["source"] == "test"]:
        sys.exit("Stopped: the scored images are not the official test images.")
    labels = np.array([r["label"] == "defective" for r in rows])
    flagged = np.array([r["prediction"] == "defective" for r in rows], dtype=float)
    benchmark = np.array([float(r["benchmark_score"]) for r in rows])
    interval = auroc_interval(labels, benchmark)
    at = scores(labels, flagged, 0.5)  # the predictions already use the threshold
    c, good, defective = at["confusion"], int((~labels).sum()), int(labels.sum())
    recall, alarms = wilson(c["found_defect"], defective), wilson(c["false_alarm"], good)
    conclusion = conclude(c["found_defect"], defective, c["false_alarm"], good, product.most_missed, product.most_false_alarms)

    with np.load(folder / "anomaly_maps.npz") as saved:
        maps = {name: saved[name] for name in PICTURES}
    empty = np.zeros(maps["benchmark"].shape[1:], dtype=bool)
    masks = np.stack([small_mask(product, r, **PICTURES["benchmark"]) if r["label"] == "defective" else empty for r in rows])
    outside = [r["path"] for r, mask in zip(rows, masks) if r["label"] == "defective" and not mask.any()]
    overlap, regions = region_overlap(maps["benchmark"], masks)
    pixel = {"auroc": pixel_auroc(maps["benchmark"], masks), "pro": overlap, "regions": regions, "outside_the_crop": outside}
    types, table = {}, []
    for kind in (k for k in product.test if k != "good"):
        members = np.array([r["type"] == kind for r in rows])
        some = members | ~labels
        found, total = int(flagged[members].sum()), int(members.sum())
        types[kind] = {"found": found, "images": total, "auroc": roc_auc(members[some], benchmark[some]),
                       "pixel_auroc": pixel_auroc(maps["benchmark"][some], masks[some]),
                       "pro": region_overlap(maps["benchmark"][some], masks[some])[0]}
        t = types[kind]
        table.append(f"| {kind.replace('_', ' ')} | {found} of {total} | {t['auroc']:.3f} | {t['pixel_auroc']:.3f} | {t['pro']:.3f} |")

    images, paper = built["images"], product.published
    lines = [f"# Anomaly detection on {product.title}: PatchCore", "",
             "Protocol A, the official MVTec AD protocol: only good training images were learned from, and the official test",
             "folder was scored once.", "",
             "## Decisions at the threshold", "",
             f"The decision memory holds patches of {images['decision']} good images. The threshold comes from {images['calibration']} other good images,",
             f"with {built['expected_false_alarm_rate']:.1%} false alarms expected.", "",
             "| Measure | Result | 95% interval |", "|---|---|---|",
             f"| Defects found (recall) | {c['found_defect']} of {defective} = {at['recall']:.1%} | {recall[0]:.1%} to {recall[1]:.1%} |",
             f"| False alarms on good images | {c['false_alarm']} of {good} = {c['false_alarm'] / good:.1%} | {alarms[0]:.1%} to {alarms[1]:.1%} |",
             f"| Precision | {at['precision']:.3f} | |", f"| F1 | {at['f1']:.3f} | |",
             f"| Accuracy | {at['accuracy']:.3f} (always answering 'defective': {defective / len(rows):.3f}) | |", "",
             f"Rule set beforehand: 'works well' means at most {product.most_missed} defects missed and {product.most_false_alarms} false alarms. "
             "'Works partly' means the", "interval for defects found lies fully above the one for false alarms.",
             f"**Result: {conclusion}.**", "",
             "## Benchmark measures", "",
             f"The benchmark memory holds patches of all {images['benchmark']} good training images, with the authors' resizing and cropping.", "",
             "| Measure | This project | Published reference |", "|---|---|---|",
             f"| Image AUROC | {roc_auc(labels, benchmark):.4f} ({interval[0]:.4f} to {interval[1]:.4f}) | {paper['auroc']:.3f} |",
             f"| Pixel AUROC | {pixel['auroc']:.4f} | {paper['pixel_auroc']:.3f} |",
             f"| PRO, up to a {PRO_LIMIT:.0%} false positive rate | {pixel['pro']:.4f} ({regions} defect regions) | {paper['pro']:.3f} |", "",
             "The published values (Roth et al., CVPR 2022, 1% memory) are a reference, not a directly equivalent result. The",
             "code, the random selection and the way regions are measured differ.",
             f"Defective images whose defect lies outside the crop: {', '.join(outside) or 'none'}.", "",
             "## By defect type", "",
             "| Type | Found at the threshold | Image AUROC | Pixel AUROC | PRO |", "|---|---|---|---|---|", *table, "",
             "Each type is compared with all good test images. The last three columns use the benchmark memory.", "",
             "## Defects that were missed", "",
             *([f"- {r['path']}, score {r['score']:.4g} (threshold {built['threshold']:.4g})" for r in rows
                if r["label"] == "defective" and r["prediction"] == "good"] or ["None"]), "",
             "## False alarms", "",
             *([f"- {r['path']}, score {r['score']:.4g} (threshold {built['threshold']:.4g})" for r in rows
                if r["label"] == "good" and r["prediction"] == "defective"] or ["None"]), "",
             "## Limits", "",
             f"- The threshold rests on only {images['calibration']} images, so the true false alarm rate is uncertain.",
             f"- Only {good} good test images. One product and one camera setup."]
    output = folder / "summary"
    output.mkdir(exist_ok=True)
    (output / "patchcore_summary.md").write_text("\n".join(lines) + "\n")
    (output / "patchcore_summary.json").write_text(json.dumps(
        {"protocol": PROTOCOL, "decision": {**at, "threshold": built["threshold"]}, "conclusion": conclusion,
         "recall_95_interval": recall, "false_alarm_rate_95_interval": alarms,
         "benchmark": {"auroc": roc_auc(labels, benchmark), "auroc_95_interval": interval, "pixel_level": pixel},
         "published_reference": paper, "types": types}, indent=2) + "\n")
    with open(folder / "calibration_scores.csv", newline="") as file:
        calibration = [float(r["score"]) for r in csv.DictReader(file)]
    draw_scores(product, rows, calibration, built["threshold"], output / "anomaly_scores.png")
    draw_maps(product, rows, maps["decision"], output / "anomaly_maps.png")
    print("\n".join(lines) + f"\n\nSaved to {output}\nSummary FINISHED.")
    return 0


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    steps = {"check": check, "build": build, "test": test, "summary": summary}
    parser.add_argument("step", choices=steps)
    parser.add_argument("product", choices=PRODUCTS)
    parser.add_argument("--approved", help="build: the approved fingerprint of the calibration list")
    parser.add_argument("--device", choices=["mps", "cpu"], default="mps")
    args = parser.parse_args()
    return steps[args.step](PRODUCTS[args.product], args)


if __name__ == "__main__":
    sys.exit(main())
