"""The manufactured parts, metal nut and screw: folders, published counts, rules and image loading.

The new scripts import tested functions from the hazelnut project but never change its files.
"""
import csv
import hashlib
import io
import sys
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageDraw
from torchvision.transforms import functional as F

PROJECT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(PROJECT / name) for name in ("training", "experiments", "analysis", "data_prep", "checks")]

from dataset import HazelnutImages  # noqa: E402
from hazelnut import sha256  # noqa: E402


@dataclass(frozen=True)
class Product:
    name: str
    side: int                # width and height of the photos
    train_good: int          # published counts: Bergmann et al., CVPR 2019, Table 1, and IJCV 2021, Table 8
    test: dict
    most_missed: int         # limits of the rule 'works well' for PatchCore, set before any image was opened
    most_false_alarms: int
    published: dict          # PatchCore with 1% memory, Roth et al., CVPR 2022, Tables S1 to S3

    @property
    def folder(self):
        return PROJECT / "data" / "raw" / self.name

    @property
    def results(self):
        return PROJECT / "results" / self.name

    @property
    def split_file(self):
        return PROJECT / "splits" / f"{self.name}_supervised_cv.csv"

    @property
    def calibration_file(self):
        return PROJECT / "splits" / f"{self.name}_calibration.csv"

    @property
    def title(self):
        return self.name.replace("_", " ")


PRODUCTS = {p.name: p for p in (
    Product("metal_nut", 700, 220, {"good": 22, "bent": 25, "color": 22, "flip": 23, "scratch": 23}, 4, 2,
            {"auroc": 0.997, "pixel_auroc": 0.984, "pro": 0.912}),
    Product("screw", 1024, 320, {"good": 41, "manipulated_front": 24, "scratch_head": 24, "scratch_neck": 25,
                                 "thread_side": 23, "thread_top": 23}, 5, 4,
            {"auroc": 0.964, "pixel_auroc": 0.992, "pro": 0.971}))}


def list_images(product):
    """Every image of the official training and test folders. 'path' is relative to the product folder."""
    if not product.folder.is_dir():
        sys.exit(f"The {product.title} images are missing. Expected them in {product.folder}")
    records = []
    for path in sorted(product.folder.glob("t*/*/*.png")):
        source, kind = path.relative_to(product.folder).parts[:2]
        if source in ("train", "test") and not path.name.startswith("."):
            records.append({"path": path.relative_to(product.folder).as_posix(), "source": source, "type": kind,
                            "label": "good" if kind == "good" else "defective"})
    return records


def read_list(path, fingerprint):
    """Read a split or calibration file, after checking that it is exactly the approved one."""
    if not path.exists():
        sys.exit(f"The file is missing: {path}. Run parts/prepare.py first.")
    found = sha256(path)[:16]
    if found != fingerprint:
        sys.exit(f"Stopped: the fingerprint of {path.name} is {found}, but {fingerprint} was given as approved.")
    with open(path, newline="") as file:
        return list(csv.DictReader(file))


class PartImages(HazelnutImages):
    """Images of one product, resized once and kept in memory. With `crop`, only the centre of that size is kept."""

    def __init__(self, product, records, image_size, augment=None, crop=None):
        self.folder, self.crop = product.folder, crop
        super().__init__(records, image_size, augment)

    def _read(self, record, image_size):
        content = (self.folder / record["path"]).read_bytes()
        if hashlib.sha256(content).hexdigest() != record["sha256"]:
            sys.exit(f"Stopped: {record['path']} has changed since the lists were made.")
        with Image.open(io.BytesIO(content)) as image:
            picture = F.pil_to_tensor(image.convert("RGB").resize((image_size, image_size), Image.Resampling.BILINEAR))
        return F.center_crop(picture, self.crop) if self.crop else picture


class QuarterTurns:
    """Turns by 0, 90, 180 or 270 degrees and small light changes. It never mirrors: that would imitate 'flip'."""

    def __init__(self, brightness, contrast):
        self.brightness, self.contrast = brightness, contrast

    def __call__(self, image):
        chance = torch.rand(3).tolist()
        image = torch.rot90(image, int(4 * chance[0]), (1, 2))
        image = F.adjust_brightness(image, 1 + (2 * chance[1] - 1) * self.brightness)
        return F.adjust_contrast(image, 1 + (2 * chance[2] - 1) * self.contrast)


def read_mask(product, record):
    path = product.folder / "ground_truth" / record["type"] / f"{Path(record['path']).stem}_mask.png"
    with Image.open(path) as image:
        return np.asarray(image.convert("L")) > 0


def draw_sheet(items, output, columns, side=230):
    """A sheet of pictures with a caption above each. Items are (picture, caption) with a path, image or array."""
    text = 34
    rows = max(1, -(-len(items) // columns))
    sheet = Image.new("RGB", (columns * side, rows * (side + text)), "white")
    pen = ImageDraw.Draw(sheet)
    for index, (picture, caption) in enumerate(items):
        x, y = index % columns * side, index // columns * (side + text)
        if isinstance(picture, Path):
            with Image.open(picture) as image:
                picture = image.convert("RGB")
        elif isinstance(picture, np.ndarray):
            picture = Image.fromarray(picture)
        pen.text((x + 3, y + 3), caption, fill="black")
        sheet.paste(picture.resize((side - 4, side - 4), Image.Resampling.BILINEAR), (x, y + text))
    sheet.save(output)
