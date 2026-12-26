"""Anomaly detection with PatchCore, following the official MVTec AD protocol for hazelnut.

    python experiments/anomaly_detection.py check      measure time and memory on some training images; saves no result
    python experiments/anomaly_detection.py build      fill the memory and set the threshold, from good training images only
    python experiments/anomaly_detection.py test       score the official test folder, once
    python experiments/anomaly_detection.py summary    report the result and the comparison with the classifier

This is protocol A: only good images from the official training folder are learned from, and the whole official test
folder is used unchanged. The method and settings follow PatchCore (Roth et al., CVPR 2022) and its authors' code,
except that the whole photo is resized to 224 x 224 instead of being cropped. Earlier experiments are only read.
"""
import argparse
import csv
import hashlib
import json
import sys
import time
from math import comb
from pathlib import Path

import cv2
import matplotlib.pyplot as plt
import numpy as np
import torch
from matplotlib.colors import to_rgb
from PIL import Image
from torch.nn import functional as F
from torchvision.models import Wide_ResNet50_2_Weights, wide_resnet50_2

PROJECT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(PROJECT / "training"), str(PROJECT / "analysis")]

from dataset import FOLDS, HazelnutImages, load_split  # noqa: E402
from gradcam_masks import read_mask  # noqa: E402
from metrics import BLUE, INK, MUTED, ORANGE, roc_auc, scores, tidy  # noqa: E402
from summarise import combine_tests, find_runs, wilson  # noqa: E402
from checkpoint import MODELS, MemoryMonitor, normalise, pick_device, synchronize  # noqa: E402
from fetch_pilot_images import download  # noqa: E402

RESULTS = PROJECT / "results"
FINGERPRINT = "687eb6f36342ad13"  # the approved split file, read only for checksums and groups of repeated nuts
SETTINGS = {"image_size": 224, "layers": ["layer2", "layer3"], "patch_size": 3, "dimensions": 1024,
            "memory_share": 0.01, "projection": 128, "starting_points": 10, "smoothing": 4,
            "threshold_percentile": 95, "seed": 42}
MOST_FALSE_ALARMS, SIGNIFICANCE = 4, 0.05  # the rule for the main question, set before any test
QUESTION = "print"                         # the unknown type that the classifier mostly missed
PRO_LIMIT = 0.3                            # largest false positive rate for the region overlap


# ---------------------------------------------------------------- PatchCore

def pretrained_weights():
    """ImageNet weights, stored in the project folder and checked against their published hash."""
    url = Wide_ResNet50_2_Weights.IMAGENET1K_V1.url
    path = MODELS / url.rsplit("/", 1)[-1]
    if not path.exists():
        print(f"Downloading pretrained WideResNet-50 weights (132 MB) from {url}")
        MODELS.mkdir(exist_ok=True)
        path.write_bytes(download(url))
    if not hashlib.sha256(path.read_bytes()).hexdigest().startswith(path.stem.rsplit("-", 1)[-1]):
        path.unlink()
        sys.exit("The pretrained weights were damaged in transit and have been removed. Please run again.")
    return torch.load(path, map_location="cpu", weights_only=True)


def averaging(inputs, outputs):
    """Matrix that averages neighbouring values to shorten a vector, as PatchCore does."""
    return F.adaptive_avg_pool1d(torch.eye(inputs), outputs)


class PatchFeatures:
    """Describes every patch of an image with 1,024 numbers from two middle layers of a fixed network."""

    def __init__(self, device):
        network = wide_resnet50_2(weights=None)
        network.load_state_dict(pretrained_weights())
        self.network, self.device = network.to(device).eval(), device
        size, neighbours = SETTINGS["dimensions"], SETTINGS["patch_size"] ** 2
        self.shorten = [averaging(channels * neighbours, size).to(device) for channels in (512, 1024)]
        self.join = averaging(2 * size, size).to(device)

    def _patches(self, features, shorten):
        """Each position together with its 3 x 3 neighbourhood, shortened to 1,024 numbers."""
        size = SETTINGS["patch_size"]
        height, width = features.shape[-2:]
        padded = F.pad(features, [size // 2] * 4)
        around = [padded[:, :, y:y + height, x:x + width] for y in range(size) for x in range(size)]
        return torch.stack(around, dim=2).flatten(1, 2).permute(0, 2, 3, 1) @ shorten

    @torch.no_grad()
    def __call__(self, picture):
        n = self.network
        x = normalise(picture[None]).to(self.device)
        x = n.layer1(n.maxpool(n.relu(n.bn1(n.conv1(x)))))
        fine = n.layer2(x)
        coarse = self._patches(n.layer3(fine), self.shorten[1]).permute(0, 3, 1, 2)
        fine = self._patches(fine, self.shorten[0])
        coarse = F.interpolate(coarse, size=fine.shape[1:3], mode="bilinear", align_corners=False).permute(0, 2, 3, 1)
        return (torch.cat([fine, coarse], dim=-1) @ self.join).flatten(0, 2)


def projection(generator):
    """Random projection that keeps distances roughly equal, so that patches can be selected faster."""
    return torch.randn(SETTINGS["dimensions"], SETTINGS["projection"], generator=generator) / SETTINGS["projection"] ** 0.5


def farthest_points(points, count, generator):
    """Greedy selection: each new point is the one farthest from all points chosen so far."""
    start = torch.randperm(len(points), generator=generator)[:SETTINGS["starting_points"]]
    nearest = torch.stack([((points - points[i]) ** 2).sum(1).sqrt() for i in start.tolist()]).mean(0)
    chosen = []
    for _ in range(count):
        index = nearest.argmax()
        chosen.append(index)
        nearest = torch.minimum(nearest, ((points - points[index]) ** 2).sum(1).sqrt())
    return torch.stack(chosen).cpu()


def choose_memory(features, device):
    """The 1% of all patches that represents them best. `features` has the shape images x patches x numbers."""
    generator = torch.Generator().manual_seed(SETTINGS["seed"])
    matrix = projection(generator)
    points = torch.cat([image @ matrix for image in features]).to(device)
    chosen = farthest_points(points, int(len(points) * SETTINGS["memory_share"]), generator)
    patches = features.shape[1]
    return features[chosen // patches, chosen % patches]


def patch_scores(patches, memory):
    """Squared distance from each patch to its nearest patch in memory."""
    distances = (patches ** 2).sum(1, keepdim=True) + (memory ** 2).sum(1)[None] - 2 * patches @ memory.T
    return distances.min(dim=1).values.clamp_min(0)


def anomaly_map(values):
    """Patch scores enlarged to the size of the input image and smoothed."""
    side, size, sigma = int(len(values) ** 0.5), SETTINGS["image_size"], SETTINGS["smoothing"]
    enlarged = F.interpolate(values.cpu().view(1, 1, side, side), size=(size, size), mode="bilinear", align_corners=False)
    width = 2 * int(4 * sigma + 0.5) + 1
    return cv2.GaussianBlur(enlarged[0, 0].numpy(), (width, width), sigma, borderType=cv2.BORDER_REFLECT)


def describe(images, extract):
    """Features of all images in one block of memory."""
    first = extract(images.images[0]).cpu()
    features = torch.empty(len(images), *first.shape)
    for index, picture in enumerate(images.images):
        features[index] = extract(picture).cpu()
        if (index + 1) % 100 == 0:
            print(f"    {index + 1} of {len(images)} images described", flush=True)
    return features


# ---------------------------------------------------------------- steps

def check(train, device):
    """Measure speed and memory on a few training images, then estimate the build step."""
    sample = HazelnutImages(train[:40], SETTINGS["image_size"])
    extract = PatchFeatures(device)
    extract(sample.images[0])
    with MemoryMonitor(device) as memory:
        started = time.perf_counter()
        features = describe(sample, extract)
        per_image = (time.perf_counter() - started) / len(sample)
        total = len(train) * features.shape[1]
        points = torch.randn(total, SETTINGS["projection"]).to(device)
        synchronize(device)
        started = time.perf_counter()
        farthest_points(points, 100, torch.Generator().manual_seed(0))
        per_step = (time.perf_counter() - started) / 100
    share = SETTINGS["memory_share"]
    steps = total * share + FOLDS * total * (1 - 1 / FOLDS) * share
    minutes = (len(train) * per_image + steps * per_step) / 60
    print(f"Training: {len(train)} good images, {total:,} patches, {int(total * share):,} of them kept in memory")
    print(f"Speed: {1000 * per_image:.0f} ms per image, {1000 * per_step:.1f} ms per selected patch")
    print(f"Estimate for the build step: about {max(1, round(minutes))} minutes, "
          f"with {total * SETTINGS['dimensions'] * 4 / 1e9:.2f} GB for all patch descriptions")
    print(f"Memory in this check: {memory.summary()}")
    on_cpu = PatchFeatures(torch.device("cpu"))(sample.images[0])
    difference = float((features[0] - on_cpu).norm() / on_cpu.norm())
    print(f"Patch descriptions compared with the CPU: relative difference {difference:.1e} (must be under 0.001)")
    ok = bool(torch.isfinite(features).all()) and difference < 1e-3
    print(f"\nCheck {'PASSED' if ok else 'FAILED'}. Only training images were opened, and no result was saved.")
    return 0 if ok else 1


def build(train, folder, device):
    if (folder / "test_predictions.csv").exists():
        sys.exit("Stopped: the test folder has already been scored, so the memory and threshold stay as they are.")
    folder.mkdir(parents=True, exist_ok=True)
    started = time.perf_counter()
    with MemoryMonitor(device) as monitor:
        features = describe(HazelnutImages(train, SETTINGS["image_size"]), PatchFeatures(device))
        # Threshold: each good image is scored by a memory that holds no photo of the same nut.
        held_out = torch.empty(len(train))
        folds = torch.tensor([r["fold"] for r in train])
        for fold in range(FOLDS):
            inside = (folds != fold).nonzero().flatten()
            outside = (folds == fold).nonzero().flatten()
            if {train[i]["group"] for i in inside.tolist()} & {train[i]["group"] for i in outside.tolist()}:
                sys.exit("Stopped: photos of one nut are in more than one fold.")
            memory = choose_memory(features[inside], device).to(device)
            for i in outside.tolist():
                held_out[i] = patch_scores(features[i].to(device), memory).max().cpu()
            print(f"    threshold: part {fold + 1} of {FOLDS} done", flush=True)
        threshold = float(np.percentile(held_out.numpy(), SETTINGS["threshold_percentile"]))
        memory = choose_memory(features, device)
    minutes = (time.perf_counter() - started) / 60
    torch.save({"memory": memory, "threshold": threshold, "settings": SETTINGS}, folder / "memory.pt")
    with open(folder / "training_scores.csv", "w", newline="") as file:
        writer = csv.writer(file, lineterminator="\n")
        writer.writerow(["path", "score_without_this_nut"])
        writer.writerows((r["path"], repr(float(s))) for r, s in zip(train, held_out))
    (folder / "build.json").write_text(json.dumps(
        {"protocol": "A: official MVTec AD protocol", "method": "PatchCore, WideResNet-50", "settings": SETTINGS,
         "training_images": len(train), "patches_in_memory": len(memory), "threshold": threshold,
         "minutes": round(minutes, 1), "device": device.type, "memory_use": monitor.summary()}, indent=2) + "\n")
    above = int((held_out >= threshold).sum())
    print(f"\nMemory: {len(memory):,} patches from {len(train)} good training images")
    print(f"Threshold: {threshold:.4f}. {above} of {len(train)} good training images score above it.")
    print(f"Time: {minutes:.1f} minutes. {monitor.summary()}")
    print("\nBuild FINISHED. The test images were not opened.")
    return 0


def test(records, folder, device):
    if not (folder / "memory.pt").exists():
        sys.exit("Stopped: run the build step first.")
    if (folder / "test_predictions.csv").exists():
        sys.exit("Stopped: the test folder has already been scored. It is scored only once.")
    saved = torch.load(folder / "memory.pt", map_location="cpu", weights_only=True)
    if saved["settings"] != SETTINGS:
        sys.exit("Stopped: the settings have changed since the build step.")
    extract, memory = PatchFeatures(device), saved["memory"].to(device)
    rows, maps = [], []
    for record, picture in zip(records, HazelnutImages(records, SETTINGS["image_size"]).images):
        values = patch_scores(extract(picture), memory)
        score = float(values.max())
        rows.append([record["path"], record["type"], record["label"], repr(score),
                     "defective" if score >= saved["threshold"] else "good"])
        maps.append(anomaly_map(values))
    np.savez_compressed(folder / "anomaly_maps.npz", maps=np.stack(maps), paths=[r[0] for r in rows])
    with open(folder / "test_predictions.csv", "w", newline="") as file:
        writer = csv.writer(file, lineterminator="\n")
        writer.writerow(["path", "type", "label", "score", "prediction"])
        writer.writerows(rows)
    print(f"Test FINISHED. {len(rows)} official test images scored once. Run the summary step to see the result.")
    return 0


# ---------------------------------------------------------------- measures

def auroc_interval(labels, values, repeats=2000):
    """95% bootstrap interval. Good and defective images are drawn separately."""
    generator = np.random.default_rng(SETTINGS["seed"])
    good, bad = values[labels == 0], values[labels == 1]
    order = np.r_[np.zeros(len(good)), np.ones(len(bad))]
    areas = [roc_auc(order, np.r_[generator.choice(good, len(good)), generator.choice(bad, len(bad))]) for _ in range(repeats)]
    return [float(v) for v in np.percentile(areas, [2.5, 97.5])]


def mcnemar(first, second):
    """Exact two-sided McNemar test for two methods on the same images."""
    only_first = sum(a and not b for a, b in zip(first, second))
    only_second = sum(b and not a for a, b in zip(first, second))
    n = only_first + only_second
    return min(1.0, 2 * sum(comb(n, k) for k in range(min(only_first, only_second) + 1)) / 2 ** n) if n else 1.0


def small_mask(record):
    """The ground-truth mask at the size of the anomaly map."""
    mask, size = read_mask(record), (SETTINGS["image_size"],) * 2
    share = np.asarray(Image.fromarray(mask.astype(np.float32)).resize(size, Image.Resampling.BOX))
    return share >= 0.5 if (share >= 0.5).any() else share > 0


def pixel_auroc(maps, masks):
    normal, defect = np.sort(maps[~masks]), maps[masks]
    below = np.searchsorted(normal, defect, "left") + np.searchsorted(normal, defect, "right")
    return float(below.mean() / 2 / len(normal))


def region_overlap(maps, masks):
    """PRO: average share of each defect region that is marked, for false positive rates from 0 to 30%."""
    normal = np.sort(maps[~masks])
    ranks = np.linspace(1, np.ceil(PRO_LIMIT * len(normal)), 2000).astype(int)
    cuts = normal[len(normal) - ranks]
    rates = 1 - np.searchsorted(normal, cuts, "left") / len(normal)
    found = []
    for image, mask in zip(maps, masks):
        count, regions = cv2.connectedComponents(mask.astype(np.uint8))
        for region in range(1, count):
            values = np.sort(image[regions == region])
            found.append(1 - np.searchsorted(values, cuts, "left") / len(values))
    grid = np.linspace(0, PRO_LIMIT, 2000)
    overlap = np.interp(grid, np.r_[0, rates], np.r_[0, np.mean(found, axis=0)])
    return float(np.trapezoid(overlap, grid) / PRO_LIMIT), len(found)


# ---------------------------------------------------------------- summary

def read_classifier(finished, unseen, records):
    """Predictions of the earlier experiments for the same test images. True means 'defective'."""
    runs, _ = find_runs(finished)
    known = {r["path"]: r["prediction"] == "defective" for r in combine_tests(runs, records)}
    hidden = {}
    with open(unseen / "summary" / "unseen_predictions.csv", newline="") as file:
        for r in csv.DictReader(file):
            hidden.setdefault(r["hidden_type"], {})[r["path"]] = r["prediction"] == "defective"
    return known, hidden


def draw_scores(rows, training, threshold, output):
    """Every image as one dot, by type, with the threshold."""
    groups = [("training, good", training)] + [
        ("test, good" if name == "good" else name, [r["score"] for r in rows if r["type"] == name]) for name in ["good", *sorted({r["type"] for r in rows} - {"good"})]]
    figure, axis = plt.subplots(figsize=(8, 4.2), facecolor="white", layout="constrained")
    generator = np.random.default_rng(0)
    for line, (_, values) in enumerate(reversed(groups)):
        values = np.asarray(values)
        height = line + generator.uniform(-0.22, 0.22, len(values))
        for flagged, colour in ((False, BLUE), (True, ORANGE)):
            some = (values >= threshold) == flagged
            axis.plot(values[some], height[some], "o", color=colour, markersize=6, alpha=0.8, markeredgecolor="white",
                      markeredgewidth=0.6, label=("Called defective" if flagged else "Called good") if line == 0 else None)
    axis.axvline(threshold, color=INK, linewidth=1, linestyle=(0, (4, 3)), label="Threshold, from training images")
    tidy(axis)
    axis.grid(visible=False)
    axis.set_yticks(range(len(groups)), [name for name, _ in reversed(groups)], color=INK)
    axis.set_xlabel("Anomaly score", color=MUTED)
    axis.legend(frameon=False, fontsize=9, labelcolor=MUTED, ncols=3, loc="lower left", bbox_to_anchor=(0, 1))
    figure.suptitle("PatchCore anomaly scores of the official hazelnut images", x=0.01, ha="left", color=INK, fontsize=12)
    figure.savefig(output, dpi=150)
    plt.close(figure)


def draw_maps(rows, maps, output):
    """For each type the image with the highest and the lowest score. All maps share one colour scale."""
    chosen = []
    for name in ["good", *sorted({r["type"] for r in rows} - {"good"})]:
        ranked = sorted((r["score"], i) for i, r in enumerate(rows) if r["type"] == name)
        chosen += [(ranked[-1][1], "highest"), (ranked[0][1], "lowest")]
    low = np.median(maps[[r["type"] == "good" for r in rows]])
    high = np.percentile(maps, 99.9)
    figure, axes = plt.subplots(len(chosen) // 2, 4, figsize=(7.2, 1.03 * len(chosen) + 0.7), facecolor="white", layout="constrained")
    for place, (index, which) in enumerate(chosen):
        row = rows[index]
        pair = axes[place // 2, 2 * (place % 2):2 * (place % 2) + 2]
        picture = HazelnutImages([row], SETTINGS["image_size"]).images[0].permute(1, 2, 0).numpy()
        colour = np.zeros((*picture.shape[:2], 4))
        colour[..., :3] = to_rgb(BLUE)
        colour[..., 3] = 0.85 * np.clip((maps[index] - low) / (high - low), 0, 1)
        for axis in pair:
            axis.imshow(picture)
            if row["label"] == "defective":
                axis.contour(small_mask(row).astype(float), levels=[0.5], colors="white", linewidths=1)
            axis.axis("off")
        pair[1].imshow(colour)
        pair[0].set_title(f"{row['path'].removeprefix('test/').removesuffix('.png')}, {which} score\n"
                          f"{row['score']:.3g}, called {row['prediction']}", loc="left", fontsize=8, color=INK)
    figure.suptitle("Highest and lowest anomaly score of each type\nBlue: anomaly map, same scale everywhere. "
                    "White line: ground-truth mask.", x=0.01, ha="left", fontsize=10, color=INK)
    figure.savefig(output, dpi=130)
    plt.close(figure)


def summary(records, folder, finished, unseen):
    if not (folder / "test_predictions.csv").exists():
        sys.exit("Stopped: run the test step first.")
    built = json.loads((folder / "build.json").read_text())
    threshold = built["threshold"]
    with open(folder / "test_predictions.csv", newline="") as file:
        saved = list(csv.DictReader(file))
    if [r["path"] for r in saved] != [r["path"] for r in records]:
        sys.exit("Stopped: the scored images are not the official test images.")
    rows = [{**record, "score": float(r["score"]), "prediction": r["prediction"]} for record, r in zip(records, saved)]
    labels = np.array([r["label"] == "defective" for r in rows], dtype=float)
    values = np.array([r["score"] for r in rows])
    image = {"auroc": roc_auc(labels, values), "auroc_95_interval": auroc_interval(labels, values),
             **scores(labels, values, threshold)}
    c = image["confusion"]
    good, defective = int((labels == 0).sum()), int(labels.sum())
    recall, alarms = wilson(c["found_defect"], defective), wilson(c["false_alarm"], good)

    maps = np.load(folder / "anomaly_maps.npz")["maps"]
    empty = np.zeros(maps.shape[1:], dtype=bool)
    masks = np.stack([small_mask(r) if r["label"] == "defective" else empty for r in rows])
    overlap, regions = region_overlap(maps, masks)
    pixel = {"auroc": pixel_auroc(maps, masks), "pro": overlap, "regions": regions}

    known, hidden = read_classifier(finished, unseen, records)
    found = {r["path"]: r["prediction"] == "defective" for r in rows}
    types, table = {}, []
    for name in sorted(hidden):
        paths = [r["path"] for r in rows if r["type"] == name]
        mine, other = [found[p] for p in paths], [hidden[name][p] for p in paths]
        types[name] = {"images": len(paths), "patchcore": sum(mine), "patchcore_95_interval": wilson(sum(mine), len(paths)),
                       "classifier_type_hidden": sum(other), "classifier_all_types": sum(known[p] for p in paths),
                       "mcnemar_p_against_type_hidden": mcnemar(mine, other)}
        table.append(f"| {name} | {sum(mine)} of {len(paths)} | {sum(other)} of {len(paths)} | {types[name]['classifier_all_types']} of {len(paths)} |")
    normal = [r["path"] for r in rows if r["label"] != "defective"]
    hidden_alarms = [sum(answers[p] for p in normal) for _, answers in sorted(hidden.items())]
    span = f"{min(hidden_alarms)}" if len(set(hidden_alarms)) == 1 else f"{min(hidden_alarms)} to {max(hidden_alarms)}"
    q = types[QUESTION]
    helps = (q["patchcore"] > q["classifier_type_hidden"] and q["mcnemar_p_against_type_hidden"] < SIGNIFICANCE
             and c["false_alarm"] <= MOST_FALSE_ALARMS)
    missed = [r for r in rows if r["label"] == "defective" and r["prediction"] == "good"]
    false = [r for r in rows if r["label"] != "defective" and r["prediction"] == "defective"]
    lines = ["# Anomaly detection on hazelnut: PatchCore", "",
             "Protocol A, the official MVTec AD protocol: only good training images were learned from, and the whole official",
             "test folder was scored once. The threshold comes from good training images only.", "",
             "## Image level (main result)", "", "| Measure | Result | 95% interval |", "|---|---|---|",
             f"| AUROC | {image['auroc']:.4f} | {image['auroc_95_interval'][0]:.4f} to {image['auroc_95_interval'][1]:.4f} |",
             f"| Defects found (recall) | {c['found_defect']} of {defective} = {image['recall']:.1%} | {recall[0]:.1%} to {recall[1]:.1%} |",
             f"| False alarms on good images | {c['false_alarm']} of {good} = {c['false_alarm'] / good:.1%} | {alarms[0]:.1%} to {alarms[1]:.1%} |",
             f"| Precision | {image['precision']:.3f} | |", f"| F1 | {image['f1']:.3f} | |", "",
             "## Pixel level (separate question: where is the defect?)", "", "| Measure | Result |", "|---|---|",
             f"| Pixel AUROC | {pixel['auroc']:.4f} |",
             f"| PRO, up to a {PRO_LIMIT:.0%} false positive rate | {pixel['pro']:.4f} ({regions} defect regions) |", "",
             "Measured at 224 x 224 pixels. Pixel AUROC is high for most methods, because most pixels are background.", "",
             "## Next to the classifier, on the same test images", "",
             "The columns learned from different things, so this is not a ranking. Only PatchCore follows the official protocol.", "",
             "| | PatchCore: good nuts only | Classifier with this type hidden | Classifier trained on all types |", "|---|---|---|---|",
             *table,
             f"| False alarms on {good} good images | {c['false_alarm']} | {span} | {sum(known[p] for p in normal)} |", "",
             f"## Main question: does it find the unknown type '{QUESTION}'?", "",
             f"Rule set before testing: it helps if it finds significantly more of the same images (exact McNemar p below {SIGNIFICANCE})",
             f"with at most {MOST_FALSE_ALARMS} false alarms on the good images.",
             f"PatchCore {q['patchcore']} of {q['images']}, classifier with '{QUESTION}' hidden {q['classifier_type_hidden']} of {q['images']}, "
             f"p = {q['mcnemar_p_against_type_hidden']:.4f}, false alarms {c['false_alarm']}.",
             f"**Result: {'it helps' if helps else 'not shown to help'}.**", "",
             "## Defects that were missed", "",
             *([f"- {r['path']}, score {r['score']:.4g} (threshold {threshold:.4g})" for r in missed] or ["None"]), "",
             "## False alarms", "",
             *([f"- {r['path']}, score {r['score']:.4g} (threshold {threshold:.4g})" for r in false] or ["None"]), "",
             "## Limits", "",
             "- The network is larger than MobileNetV2, so a difference cannot be credited to the method alone.",
             "- The test images were known from the earlier experiments. The method and rule were set before this test.",
             "- test/good/011.png may show the same nut as five training photos. The official protocol keeps them.",
             "- If the AUROC is exactly 1, its bootstrap interval cannot show the uncertainty that remains with 110 images.",
             "- One product and one camera setup."]
    output = folder / "summary"
    output.mkdir(exist_ok=True)
    (output / "anomaly_summary.md").write_text("\n".join(lines) + "\n")
    (output / "anomaly_summary.json").write_text(json.dumps(
        {"protocol": built["protocol"], "method": built["method"], "settings": built["settings"], "image_level": image,
         "pixel_level": pixel, "types": types, "helps_with_unknown_type": bool(helps)}, indent=2) + "\n")
    with open(folder / "training_scores.csv", newline="") as file:
        training = [float(r["score_without_this_nut"]) for r in csv.DictReader(file)]
    draw_scores(rows, training, threshold, output / "anomaly_scores.png")
    draw_maps(rows, maps, output / "anomaly_maps.png")
    print("\n".join(lines) + f"\n\nSaved to {output}\nSummary FINISHED.")
    return 0


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("step", choices=["check", "build", "test", "summary"])
    parser.add_argument("--finished", type=Path, default=RESULTS / "mobilenet_v2_pilot", help="the five-fold experiment")
    parser.add_argument("--unseen", type=Path, default=RESULTS / "unseen_defects", help="the unseen defect experiment")
    parser.add_argument("--output", type=Path, default=RESULTS / "anomaly_detection")
    parser.add_argument("--device", choices=["mps", "cpu"], default="mps")
    args = parser.parse_args()

    records = load_split(FINGERPRINT)
    train = [r for r in records if r["source"] == "train"]
    official_test = [r for r in records if r["source"] == "test"]
    if any(r["label"] == "defective" for r in train):
        sys.exit("Stopped: a defective image is in the training images.")
    print(f"Images verified. Official training folder: {len(train)} good. Official test folder: {len(official_test)}.")
    if args.step == "check":
        return check(train, pick_device(args.device))
    if args.step == "build":
        return build(train, args.output, pick_device(args.device))
    if args.step == "test":
        return test(official_test, args.output, pick_device(args.device))
    return summary(official_test, args.output, args.finished, args.unseen)


if __name__ == "__main__":
    sys.exit(main())
