"""Load the approved hazelnut split and its images. The split is only read, never written."""
import csv
import hashlib
import io
import sys
from pathlib import Path

import torch
from PIL import Image
from torch.utils.data import Dataset
from torchvision.transforms import InterpolationMode
from torchvision.transforms import functional as F

PROJECT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(PROJECT / "data_prep"), str(PROJECT / "checks")]

from hazelnut import CATEGORY, FOLDS, SPLITS, role, sha256, verify  # noqa: E402

SPLIT_FILE = SPLITS / "hazelnut_supervised_cv.csv"


def load_split(fingerprint):
    """Read the split, after checking that it is exactly the approved one."""
    if not SPLIT_FILE.exists():
        sys.exit(f"The split file is missing: {SPLIT_FILE}")
    found = sha256(SPLIT_FILE)[:16]
    if found != fingerprint:
        sys.exit(f"Stopped: the split fingerprint is {found}, but {fingerprint} was approved.")
    with open(SPLIT_FILE, newline="") as file:
        records = [{**r, "fold": int(r["fold"]), "linked_to_test": r["linked_to_test"] == "True"}
                   for r in csv.DictReader(file)]
    verify(records)  # every test image is tested once and no duplicate group is divided
    return records


def select(records, round_number, part):
    """Images used as 'train', 'validation' or 'test' in one round (1 to 5)."""
    if not 1 <= round_number <= FOLDS:
        sys.exit(f"The round must be between 1 and {FOLDS}.")
    return [r for r in records if role(r, round_number - 1) == part]


class HazelnutImages(Dataset):
    """Images of one part, resized once and kept in memory as whole numbers from 0 to 255."""

    def __init__(self, records, image_size, augment=None):
        self.records, self.augment = records, augment
        self.images = [self._read(r, image_size) for r in records]
        self.labels = torch.tensor([float(r["label"] == "defective") for r in records])

    @staticmethod
    def _read(record, image_size):
        content = (CATEGORY / record["path"]).read_bytes()
        if hashlib.sha256(content).hexdigest() != record["sha256"]:
            sys.exit(f"Stopped: {record['path']} has changed since the split was made.")
        with Image.open(io.BytesIO(content)) as image:
            return F.pil_to_tensor(image.convert("RGB").resize((image_size, image_size), Image.Resampling.BILINEAR))

    def __len__(self):
        return len(self.records)

    def __getitem__(self, index):
        image = self.images[index]
        return (self.augment(image) if self.augment else image), self.labels[index]


class Augment:
    """Random flips, rotation and small light changes. None of them hides or creates a defect."""

    def __init__(self, flip, rotation, brightness, contrast):
        self.flip, self.rotation, self.brightness, self.contrast = flip, rotation, brightness, contrast

    def __call__(self, image):
        chance = torch.rand(5).tolist()
        if self.flip and chance[0] < 0.5:
            image = F.hflip(image)
        if self.flip and chance[1] < 0.5:
            image = F.vflip(image)
        if self.rotation:
            # The empty corners get the image's own background colour.
            background = image[:, [0, 0, -1, -1], [0, -1, 0, -1]].float().median(dim=1).values.tolist()
            angle = (2 * chance[2] - 1) * self.rotation
            image = F.rotate(image, angle, InterpolationMode.BILINEAR, fill=background)
        image = F.adjust_brightness(image, 1 + (2 * chance[3] - 1) * self.brightness)
        return F.adjust_contrast(image, 1 + (2 * chance[4] - 1) * self.contrast)
