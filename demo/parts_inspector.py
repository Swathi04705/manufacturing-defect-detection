"""Inspect one photo of a metal nut or a screw with the saved models. The page parts_app.py uses this file.

    python demo/parts_inspector.py      check that the page gives the same answers as the saved test results

Both parts are judged by a supervised classifier and by PatchCore, which only knows good parts.
Nothing is trained or changed, and the hazelnut demo is only imported.
"""
import argparse
import csv
import hashlib
import json
import sys
import threading
import tomllib
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torchvision.transforms import functional as F

PROJECT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT / "parts"))

from products import PRODUCTS, read_list  # noqa: E402  (first: it sets the import paths)
from anomaly_detection import SETTINGS, PatchFeatures, anomaly_map, patch_scores  # noqa: E402
from checkpoint import build_model, grad_cam, normalise, pick_device  # noqa: E402
from classifier import parts_of  # noqa: E402
from hazelnut import FOLDS, verify  # noqa: E402
from inspector import ROUND_FOR_NEW_PHOTOS, TOLERANCE, VERDICTS, read_photo  # noqa: E402
from patchcore import PICTURES  # noqa: E402

NOT_CLEAR = ("check", "Nothing found, but this is not an all-clear",
             "Check the screw by hand. Both methods overlook many defective screws, see below.")


def read_rows(path):
    with open(path, newline="") as file:
        return list(csv.DictReader(file))


def resized(photo, side):
    return F.pil_to_tensor(photo.resize((side, side), Image.Resampling.BILINEAR))


class Part:
    """The saved models of one product, and its photos."""

    def __init__(self, product, device):
        folder = product.results / "patchcore"
        saved = torch.load(folder / "memory.pt", map_location="cpu", weights_only=True)
        if saved["settings"] != SETTINGS or saved["pictures"] != PICTURES:
            sys.exit(f"Stopped: the PatchCore settings differ from the saved memory for {product.title}.")
        self.memory, self.limit = saved["decision"].to(device), saved["threshold"]
        self.tests = read_rows(folder / "test_predictions.csv")
        training = [{**r, "type": "good", "label": "good"} for r in read_rows(product.calibration_file)]
        self.by_hash = {r["sha256"]: r for r in training + self.tests}
        # One colour scale for all photos of a product: from a typical good photo to the strongest reactions.
        maps = np.load(folder / "anomaly_maps.npz")["decision"]
        good = [r["label"] == "good" for r in self.tests]
        self.scale = float(np.median(maps[good])), float(np.percentile(maps, 99.9))
        self.load_classifiers(product, device)

    def load_classifiers(self, product, device):
        """The five models of the five-fold experiment, and which of them never saw each test photo."""
        config = tomllib.loads((PROJECT / "configs" / f"mobilenet_v2_{product.name}.toml").read_text())
        fingerprint = config["split"]["fingerprint"]
        records = [{**r, "fold": int(r["fold"]), "linked_to_test": r["linked_to_test"] == "True"}
                   for r in read_list(product.split_file, fingerprint)]
        verify(records)
        self.classifiers, self.unseen_round = {}, {}
        for number in range(1, FOLDS + 1):
            path = product.results / "five_fold" / f"round{number}" / "best_model.pt"
            saved = torch.load(path, map_location="cpu", weights_only=True)
            if (saved["product"], saved["split_fingerprint"], saved["round"], saved["hidden_type"]) != (
                    product.name, fingerprint, number, None):
                sys.exit(f"Stopped: {path} does not belong to this round of the approved split.")
            model = build_model()
            model.load_state_dict(saved["state_dict"])
            self.classifiers[number] = (model.to(device).eval(), saved["threshold"], saved["image_size"])
            self.unseen_round.update({r["path"]: number for r in parts_of(records, number, None)["test"]})


class PartsInspector:
    """The saved models of both products, loaded once."""

    def __init__(self, device):
        self.device = device
        self.lock = threading.Lock()  # two browser tabs must not use the models at the same time
        self.parts = {name: Part(product, device) for name, product in PRODUCTS.items()}
        self.extract = PatchFeatures(device)

    def find_record(self, name, content):
        """The dataset entry of this exact file, or None for a new photo."""
        return self.parts[name].by_hash.get(hashlib.sha256(content).hexdigest())

    def classify(self, part, photo, record):
        """The classifier's answer. For a test photo, it comes from the round whose model never saw it."""
        number = part.unseen_round.get(record["path"] if record else None, ROUND_FOR_NEW_PHOTOS)
        model, threshold, size = part.classifiers[number]
        image = normalise(resized(photo, size)[None])[0]
        with torch.no_grad():
            probability = float(torch.sigmoid(model(image[None].to(self.device))))
        defective = probability >= threshold
        # A heatmap is scaled to its own maximum, so it would be misleading for a photo called good.
        heat = grad_cam(model, image, self.device).numpy() if defective else None
        return {"probability": probability, "threshold": threshold, "defective": defective, "heat": heat}

    def inspect(self, name, photo, record=None):
        part = self.parts[name]
        with self.lock:
            result = self.classify(part, photo, record)
            values = patch_scores(self.extract(resized(photo, PICTURES["decision"]["image_size"])), part.memory)
        score, (low, high) = float(values.max()), part.scale
        result.update(score=score, limit=part.limit, unusual=score > part.limit,
                      map=np.clip((anomaly_map(values) - low) / (high - low), 0, 1))
        kind, title, text = VERDICTS[result["defective"], result["unusual"]]
        if name == "screw" and kind == "good":  # never an all-clear, because both methods missed many defective screws
            kind, title, text = NOT_CLEAR
        return {**result, "kind": kind, "title": title, "text": text.replace("good nuts", f"good {PRODUCTS[name].title}s")}


def tested_results():
    """The results of the finished experiments, read from their saved summaries."""
    def row(c):
        return (f"{c['found_defect']} of {c['found_defect'] + c['missed_defect']}",
                f"{c['false_alarm']} of {c['false_alarm'] + c['true_good']}")

    results = {}
    for name, product in PRODUCTS.items():
        saved = json.loads((product.results / "patchcore" / "summary" / "patchcore_summary.json").read_text())
        results[name] = {"patchcore": row(saved["decision"]["confusion"]),
                         "types": {kind: f"{t['found']} of {t['images']}" for kind, t in saved["types"].items()}}
        known = json.loads((product.results / "five_fold" / "summary" / "five_fold_summary.json").read_text())
        hidden = json.loads((product.results / "unseen" / "summary" / "unseen_summary.json").read_text())["hidden_types"]
        results[name]["classifier"] = row(known["pooled"]["confusion"])
        results[name]["known"] = {kind: f"{found} of {total}" for kind, (found, total) in known["defects_found_by_type"].items()}
        results[name]["hidden"] = {kind: f"{h['unseen_found']} of {h['unseen']}" for kind, h in hidden.items()}
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--device", choices=["mps", "cpu"], default="mps")
    inspector = PartsInspector(pick_device(parser.parse_args().device))
    failed = []
    for name, part in inspector.parts.items():
        classified = {r["path"]: r for number in part.classifiers
                      for r in read_rows(PRODUCTS[name].results / "five_fold" / f"round{number}" / "test_predictions.csv")}
        different, verdicts = [], {}
        for saved in part.tests:
            content = (PRODUCTS[name].folder / saved["path"]).read_bytes()
            result = inspector.inspect(name, read_photo(content), inspector.find_record(name, content))
            first = classified[saved["path"]]
            same = (abs(result["score"] / float(saved["decision_score"]) - 1) <= TOLERANCE
                    and result["unusual"] == (saved["prediction"] == "defective")
                    and abs(result["probability"] - float(first["probability_defective"])) <= TOLERANCE
                    and result["defective"] == (first["prediction"] == "defective"))
            if not same:
                different.append(f"{name}/{saved['path']}")
            counts = verdicts.setdefault(saved["label"], {})
            counts[result["title"]] = counts.get(result["title"], 0) + 1
        print(f"{PRODUCTS[name].title.capitalize()}: {len(part.tests) - len(different)} of {len(part.tests)} "
              "test photos give the same answers as the saved results.")
        for label, counts in sorted(verdicts.items()):
            for title, count in counts.items():
                print(f"    {label} photos: {count:>3}  {title}")
        failed += different
    print(f"\nDemo check {'FAILED: ' + ', '.join(failed) if failed else 'PASSED'}. No file was changed.")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
