"""Inspect one hazelnut photo with the saved models. The demo page uses this file; nothing is trained or changed.

    python demo/inspector.py      check that the demo gives the same answers as the saved test results

Two methods look at each photo:
- the supervised MobileNetV2 classifier, which knows four types of defect
- PatchCore, which only knows good nuts and reports anything unusual
"""
import argparse
import csv
import hashlib
import io
import json
import sys
import threading
from pathlib import Path

import cv2
import numpy as np
import torch
from matplotlib.colors import to_rgb
from PIL import Image, ImageOps
from torchvision.transforms import functional as F

PROJECT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(PROJECT / "training"), str(PROJECT / "analysis"), str(PROJECT / "experiments")]

import anomaly_detection as patchcore  # noqa: E402
from dataset import CATEGORY, load_split, role  # noqa: E402
from gradcam_masks import read_mask  # noqa: E402
from metrics import BLUE  # noqa: E402
from summarise import find_runs  # noqa: E402
from checkpoint import build_model, grad_cam, normalise, pick_device  # noqa: E402

CLASSIFIER = PROJECT / "results" / "mobilenet_v2_pilot"
UNSEEN = PROJECT / "results" / "unseen_defects"
ANOMALY = PROJECT / "results" / "anomaly_detection"
ROUND_FOR_NEW_PHOTOS = 1  # fixed in advance: the first round, not the best one
PICTURE_SIZE = 448        # size of the pictures on the page
TOLERANCE = 0.01          # largest accepted difference from a saved result

VERDICTS = {  # (classifier says defective, PatchCore says unusual): kind, title, explanation
    (False, False): ("good", "No defect found", "Neither method found a problem."),
    (True, True): ("defective", "Defective", "Both methods found a problem."),
    (False, True): ("check", "Unusual: check by hand",
                    "The classifier did not recognise a defect, but the photo differs from the good nuts. "
                    "It could be a new type of defect, or a photo taken under different conditions."),
    (True, False): ("check", "The methods disagree: check by hand",
                    "The classifier sees a defect, but the photo looks like the good nuts."),
}


def read_photo(content):
    """An RGB picture from the bytes of a file, turned upright if a camera stored it sideways."""
    with Image.open(io.BytesIO(content)) as image:
        return ImageOps.exif_transpose(image).convert("RGB")


def overlay(photo, strength, mask=None):
    """The photo with blue where `strength` (0 to 1) is high, and a white line around the true defect, if known."""
    size = (PICTURE_SIZE, PICTURE_SIZE)
    picture = np.asarray(photo.resize(size, Image.Resampling.BILINEAR), dtype=np.float32)
    if strength is not None:
        alpha = 0.8 * cv2.resize(strength.astype(np.float32), size, interpolation=cv2.INTER_LINEAR)[..., None]
        picture = (1 - alpha) * picture + alpha * 255 * np.array(to_rgb(BLUE), dtype=np.float32)
    picture = picture.round().astype(np.uint8)
    if mask is not None:
        small = cv2.resize(mask.astype(np.uint8), size, interpolation=cv2.INTER_NEAREST)
        lines, _ = cv2.findContours(small, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
        cv2.drawContours(picture, lines, -1, (255, 255, 255), 2)
    return picture


class Inspector:
    """The saved models, loaded once."""

    def __init__(self, device):
        self.device = device
        self.lock = threading.Lock()  # two browser tabs must not use the models at the same time
        self.runs, config = find_runs(CLASSIFIER)
        self.records = load_split(config["split"]["fingerprint"])
        self.by_hash = {r["sha256"]: r for r in self.records}
        self.classifiers = {}
        for number, folder in self.runs.items():
            saved = torch.load(folder / "best_model.pt", map_location="cpu", weights_only=True)
            model = build_model()
            model.load_state_dict(saved["state_dict"])
            self.classifiers[number] = (model.to(device).eval(), saved["threshold"], saved["image_size"])
        saved = torch.load(ANOMALY / "memory.pt", map_location="cpu", weights_only=True)
        if saved["settings"] != patchcore.SETTINGS:
            sys.exit("Stopped: the PatchCore settings differ from the saved memory.")
        self.memory, self.limit = saved["memory"].to(device), saved["threshold"]
        self.extract = patchcore.PatchFeatures(device)
        # The same colour scale for every photo, and the same one as in the report figure.
        maps = np.load(ANOMALY / "anomaly_maps.npz")
        good = [path.startswith("test/good/") for path in maps["paths"]]
        self.scale = float(np.median(maps["maps"][good])), float(np.percentile(maps["maps"], 99.9))

    def find_record(self, content):
        """The dataset entry of this exact file, or None for a new photo."""
        return self.by_hash.get(hashlib.sha256(content).hexdigest())

    def choose_round(self, record):
        """For an official test photo, the round whose model never saw it. Otherwise a fixed round."""
        if record is None or record["source"] != "test":
            return ROUND_FOR_NEW_PHOTOS
        return next(n for n in self.runs if role(record, n - 1) == "test")

    def inspect(self, photo, record=None):
        number = self.choose_round(record)
        model, threshold, size = self.classifiers[number]
        resize = lambda side: F.pil_to_tensor(photo.resize((side, side), Image.Resampling.BILINEAR))  # noqa: E731
        with self.lock:
            image = normalise(resize(size)[None])[0]
            with torch.no_grad():
                probability = float(torch.sigmoid(model(image[None].to(self.device))))
            defective = probability >= threshold
            # A heatmap is scaled to its own maximum, so it would be misleading for a photo called good.
            heat = grad_cam(model, image, self.device).numpy() if defective else None
            values = patchcore.patch_scores(self.extract(resize(patchcore.SETTINGS["image_size"])), self.memory)
        score, (low, high) = float(values.max()), self.scale
        unusual = score >= self.limit
        kind, title, text = VERDICTS[defective, unusual]
        return {"kind": kind, "title": title, "text": text, "round": number,
                "probability": probability, "threshold": threshold, "defective": defective, "heat": heat,
                "score": score, "limit": self.limit, "unusual": unusual,
                "map": np.clip((patchcore.anomaly_map(values) - low) / (high - low), 0, 1)}


def tested_results():
    """The results of the finished experiments, read from their saved summaries."""
    known = json.loads((CLASSIFIER / "summary" / "test_summary.json").read_text())["pooled"]["confusion"]
    hidden = json.loads((UNSEEN / "summary" / "unseen_summary.json").read_text())["hidden_types"]
    unusual = json.loads((ANOMALY / "summary" / "anomaly_summary.json").read_text())["image_level"]["confusion"]

    def row(c):
        return (f"{c['found_defect']} of {c['found_defect'] + c['missed_defect']}",
                f"{c['false_alarm']} of {c['false_alarm'] + c['true_good']}")

    return {"classifier": row(known), "patchcore": row(unusual),
            "hidden": {name: f"{h['unseen_found']} of {h['unseen']}" for name, h in sorted(hidden.items())}}


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--device", choices=["mps", "cpu"], default="mps")
    inspector = Inspector(pick_device(parser.parse_args().device))
    saved, scored = {}, {}
    for folder in inspector.runs.values():
        with open(folder / "test_predictions.csv", newline="") as file:
            saved.update({r["path"]: r for r in csv.DictReader(file)})
    with open(ANOMALY / "test_predictions.csv", newline="") as file:
        scored.update({r["path"]: r for r in csv.DictReader(file)})
    different, verdicts = [], {}
    tests = [r for r in inspector.records if r["source"] == "test"]
    for record in tests:
        content = (CATEGORY / record["path"]).read_bytes()
        result = inspector.inspect(read_photo(content), inspector.find_record(content))
        first, second = saved[record["path"]], scored[record["path"]]
        same = (abs(result["probability"] - float(first["probability_defective"])) <= TOLERANCE
                and abs(result["score"] / float(second["score"]) - 1) <= TOLERANCE
                and result["defective"] == (first["prediction"] == "defective")
                and result["unusual"] == (second["prediction"] == "defective"))
        if not same:
            different.append(record["path"])
        key = "defective photos" if record["label"] == "defective" else "good photos"
        verdicts.setdefault(key, {}).setdefault(result["title"], []).append(record["path"])
    print(f"Compared with the saved results: {len(tests) - len(different)} of {len(tests)} test photos give the same answers.")
    for key, titles in sorted(verdicts.items()):
        print(f"  {key}: " + ", ".join(f"{title} {len(paths)}" for title, paths in titles.items()))
    print(f"\nDemo check {'FAILED: ' + ', '.join(different) if different else 'PASSED'}. No file was changed.")
    return 1 if different else 0


if __name__ == "__main__":
    sys.exit(main())
