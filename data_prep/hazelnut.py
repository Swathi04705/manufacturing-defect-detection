"""Prepare the MVTec AD hazelnut images: verify the folders, find duplicates and save the splits.

    python data_prep/hazelnut.py structure
    python data_prep/hazelnut.py check
    python data_prep/hazelnut.py split

The images are read from data/raw/hazelnut and never changed. Nothing here downloads,
extracts or trains anything.
"""
import argparse
import csv
import hashlib
import json
import random
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageDraw

PROJECT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT / "checks"))

CATEGORY = PROJECT / "data" / "raw" / "hazelnut"
RESULTS = PROJECT / "results" / "hazelnut"
ARCHIVE_INFO = RESULTS / "archive.json"
INVENTORY = RESULTS / "inventory.json"
SPLITS = PROJECT / "splits"
CONFIRMED = PROJECT / "data_prep" / "confirmed_duplicates.csv"

# Published counts: Bergmann et al., CVPR 2019, Table 1.
EXPECTED = {"train good": 391, "test good": 40, "test defective": 70, "defect types": 4}
SEED = 42
FOLDS = 5
NEAR_IDENTICAL = 1.0  # mean brightness difference (0-255) below which two pictures count as the same
PAIRS_TO_REVIEW = 12


def sha256(path):
    with open(path, "rb") as file:
        return hashlib.file_digest(file, "sha256").hexdigest()


# ---------------------------------------------------------------- structure

def published_counts(records):
    counts = Counter((r["source"], r["label"]) for r in records)
    return {"train good": counts["train", "good"], "test good": counts["test", "good"],
            "test defective": counts["test", "defective"],
            "defect types": len({r["type"] for r in records if r["label"] == "defective"})}


def structure(args):
    """Compare folders and file names with the official layout, without opening any image."""
    print(f"Folder: {CATEGORY}")
    missing = [name for name in ("train", "test", "ground_truth") if not (CATEGORY / name).is_dir()]
    if missing:
        print(f"[FAIL] Missing folders: {', '.join(missing)}")
        if (CATEGORY / "hazelnut").is_dir():
            print("There is a second hazelnut folder inside this one. The images may be one level too deep.")
        return 1
    records = list_images()
    folders = {name: sorted(p.name for p in (CATEGORY / name).iterdir() if p.is_dir())
               for name in ("train", "test", "ground_truth")}
    defects = [name for name in folders["test"] if name != "good"]
    masks = {f"{p.parent.name}/{p.name}" for p in (CATEGORY / "ground_truth").glob("*/*.png")
             if not p.name.startswith(".")}
    needed = {f"{r['type']}/{Path(r['path']).stem}_mask.png" for r in records if r["label"] == "defective"}
    found = published_counts(records)
    files = [p for p in CATEGORY.rglob("*") if p.is_file()]
    checks = [
        ("The training folder contains only 'good'", folders["train"] == ["good"], folders["train"]),
        ("The test folder has 'good' and defect folders", "good" in folders["test"] and bool(defects), folders["test"]),
        ("Mask folders match the defect folders", folders["ground_truth"] == defects, folders["ground_truth"]),
        ("Counts match the published dataset", found == EXPECTED, found),
        ("Every defective image has exactly one mask", masks == needed,
         f"{len(masks)} masks, {len(needed - masks)} missing, {len(masks - needed)} unexpected"),
    ]
    for name, ok, detail in checks:
        print(f"[{'PASS' if ok else 'FAIL'}] {name}: {detail}")
    print(f"Files: {len(files)}, {sum(p.stat().st_size for p in files) / 1e6:.0f} MB")
    if args.archive:
        archive = args.archive.expanduser()
        if archive.is_file():
            info = {"file": archive.name, "bytes": archive.stat().st_size, "sha256": sha256(archive)}
            RESULTS.mkdir(parents=True, exist_ok=True)
            ARCHIVE_INFO.write_text(json.dumps(info, indent=2))
            print(f"Archive fingerprint recorded: {info['bytes'] / 1e6:.0f} MB, SHA-256 {info['sha256']}")
        else:
            print(f"Note: {archive} was not found, so no archive fingerprint was recorded.")
    ok = all(c[1] for c in checks)
    print("\nStructure PASSED." if ok else "\nStructure FAILED. Please stop and send me this output.")
    return 0 if ok else 1


# ---------------------------------------------------------------- check

def list_images():
    if not CATEGORY.exists():
        sys.exit(f"The hazelnut images are missing. Expected them in {CATEGORY}")
    records = []
    for path in sorted(CATEGORY.glob("t*/*/*.png")):
        source, kind = path.relative_to(CATEGORY).parts[:2]
        if source in ("train", "test") and not path.name.startswith("."):
            records.append({"path": path.relative_to(CATEGORY).as_posix(), "source": source, "type": kind,
                            "label": "good" if kind == "good" else "defective"})
    return records


def check_masks(records):
    problems = []
    for r in (r for r in records if r["label"] == "defective"):
        mask = CATEGORY / "ground_truth" / r["type"] / f"{Path(r['path']).stem}_mask.png"
        if not mask.exists():
            problems.append(f"{r['path']}: mask missing")
            continue
        with Image.open(mask) as image:
            if list(image.size) != r["size"]:
                problems.append(f"{r['path']}: mask has a different size")
            elif image.convert("L").getextrema()[1] == 0:
                problems.append(f"{r['path']}: mask is empty")
    return problems


def read_images(records):
    """Read every image once: verifies it opens and prepares the data for comparison."""
    from checkpoint import IMAGE_SIZE, normalise

    small, inputs, broken = [], [], []
    for number, r in enumerate(records, 1):
        try:
            with Image.open(CATEGORY / r["path"]) as image:
                r["size"], r["mode"] = list(image.size), image.mode
                picture = image.convert("RGB")
        except OSError as error:
            broken.append(f"{r['path']}: {error}")
            continue
        r["sha256"] = sha256(CATEGORY / r["path"])
        small.append(np.asarray(picture.convert("L").resize((64, 64), Image.Resampling.BOX), dtype=np.float32))
        inputs.append(torch.from_numpy(np.array(picture.resize((IMAGE_SIZE, IMAGE_SIZE)))).permute(2, 0, 1))
        if number % 100 == 0:
            print(f"    read {number} of {len(records)}", flush=True)
    if broken:
        return None, None, broken
    return np.stack(small), normalise(torch.stack(inputs)), broken


def pixel_differences(small):
    """Mean brightness difference between every pair, also trying mirrored and quarter-turned copies."""
    count = len(small)
    flat = small.reshape(count, -1)
    result = np.full((count, count), np.inf, dtype=np.float32)
    for i in range(count - 1):
        for mirrored in (small[i], small[i][:, ::-1]):
            for turns in range(4):
                version = np.rot90(mirrored, turns).ravel()
                result[i, i + 1:] = np.minimum(result[i, i + 1:], np.abs(flat[i + 1:] - version).mean(axis=1))
    return result


@torch.no_grad()
def appearance_similarities(inputs):
    """Similarity of pretrained MobileNetV2 features. A second opinion on look-alikes, for review only."""
    from checkpoint import mobilenet_v2, pretrained_weights

    model = mobilenet_v2(weights=None)
    model.load_state_dict(pretrained_weights())
    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    model.eval().to(device)
    features = torch.cat([model.features(inputs[i:i + 16].to(device)).mean(dim=(2, 3)).cpu()
                          for i in range(0, len(inputs), 16)])
    features = unit_length(features - features.mean(0))
    return np.triu((features @ features.T).numpy(), 1)


def unit_length(x):
    return x / x.norm(dim=1, keepdim=True).clamp_min(1e-12)


def draw_pairs(records, pairs, output):
    side, text, width = 260, 34, 2
    sheet = Image.new("RGB", (width * (2 * side + 20), -(-len(pairs) // width) * (side + text)), "white")
    draw = ImageDraw.Draw(sheet)
    for index, pair in enumerate(pairs):
        x, y = index % width * (2 * side + 20), index // width * (side + text)
        names = [records[i]["path"] for i in pair["images"]]
        draw.text((x + 4, y + 2), f"{index + 1}. {names[0]}  |  {names[1]}\n{pair['reason']}", fill="black")
        for offset, name in enumerate(names):
            with Image.open(CATEGORY / name) as image:
                sheet.paste(image.convert("RGB").resize((side - 4, side - 4)), (x + offset * side, y + text))
    sheet.save(output)


def draw_overview(records, output):
    kinds = sorted({(r["source"], r["type"]) for r in records}, reverse=True)
    side, text, columns = 180, 18, 6
    sheet = Image.new("RGB", (columns * side, len(kinds) * (side + text)), "white")
    draw = ImageDraw.Draw(sheet)
    for row, (source, kind) in enumerate(kinds):
        members = [r for r in records if (r["source"], r["type"]) == (source, kind)]
        draw.text((4, row * (side + text) + 3), f"{source}/{kind}: {len(members)} images", fill="black")
        for column, r in enumerate(members[::max(1, len(members) // columns)][:columns]):
            with Image.open(CATEGORY / r["path"]) as image:
                sheet.paste(image.convert("RGB").resize((side - 4, side - 4)),
                            (column * side, row * (side + text) + text))
    sheet.save(output)


def check(args):
    records = list_images()
    found = published_counts(records)
    outside = sum(r["source"] == "train" and r["label"] == "defective" for r in records)
    results = [("Counts match the published dataset", found == EXPECTED, found),
               ("The official training folder has only good images", outside == 0, f"{outside} defective")]
    small, inputs, broken = read_images(records)
    results.append(("Every image opens", not broken, broken or f"{len(records)} images"))
    if not broken:
        masks = check_masks(records)
        results.append(("Every defective image has a usable mask", not masks, masks or "all present"))
    print()
    for name, ok, detail in results:
        print(f"[{'PASS' if ok else 'FAIL'}] {name}: {detail}")
    if not all(ok for _, ok, _ in results):
        INVENTORY.unlink(missing_ok=True)
        print("\nCheck FAILED. Please stop and send me this output.")
        return 1

    print("\nImages per type: " + ", ".join(
        f"{s}/{t} {n}" for (s, t), n in sorted(Counter((r["source"], r["type"]) for r in records).items())))
    print("Image sizes: " + ", ".join(f"{w}x{h} {mode} ({n})" for ((w, h), mode), n in Counter(
        (tuple(r["size"]), r["mode"]) for r in records).items()))

    differences, similarities = pixel_differences(small), appearance_similarities(inputs)
    automatic = [tuple(map(int, p)) for p in np.argwhere(differences < NEAR_IDENTICAL)]
    review, seen = [], set()

    def add(i, j, reason):
        if (i, j) not in seen:
            seen.add((i, j))
            review.append({"images": [int(i), int(j)], "reason": reason})

    for i, j in automatic:
        add(i, j, f"AUTOMATIC MATCH, pixel difference {differences[i, j]:.2f}")
    size = len(records)
    for flat in np.argsort(differences, axis=None)[:PAIRS_TO_REVIEW + len(automatic)]:
        i, j = divmod(int(flat), size)
        add(i, j, f"closest pixels, difference {differences[i, j]:.2f}")
    for flat in np.argsort(-similarities, axis=None)[:PAIRS_TO_REVIEW]:
        i, j = divmod(int(flat), size)
        add(i, j, f"closest appearance, similarity {similarities[i, j]:.3f}")

    RESULTS.mkdir(parents=True, exist_ok=True)
    if not CONFIRMED.exists():
        CONFIRMED.write_text("image_a,image_b\n")  # filled in by hand after reviewing the pairs
    draw_overview(records, RESULTS / "overview.jpg")
    draw_pairs(records, review[:60], RESULTS / "pairs_to_review.jpg")
    INVENTORY.write_text(json.dumps({"images": records, "automatic_pairs": [
        [records[i]["path"], records[j]["path"]] for i, j in automatic]}, indent=1))
    print(f"\nNear-identical pairs found automatically: {len(automatic)}")
    for i, j in automatic[:20]:
        print(f"    {records[i]['path']} = {records[j]['path']}")
    print(f"Closest other pair: pixel difference "
          f"{differences[differences >= NEAR_IDENTICAL].min():.2f} (automatic below {NEAR_IDENTICAL})")
    print(f"Look at: {RESULTS / 'overview.jpg'}\n         {RESULTS / 'pairs_to_review.jpg'}\n\nCheck PASSED.")
    return 0


# ---------------------------------------------------------------- split

def confirmed_pairs(known):
    if not CONFIRMED.exists():
        return []
    with open(CONFIRMED, newline="") as file:
        pairs = [(r["image_a"].strip(), r["image_b"].strip()) for r in csv.DictReader(file)]
    unknown = [p for pair in pairs for p in pair if p not in known]
    if unknown:
        sys.exit(f"{CONFIRMED.name} names images that do not exist: {unknown}")
    return pairs


def make_groups(paths, pairs):
    """Join images that are linked by any chain of duplicate pairs."""
    parent = {p: p for p in paths}

    def find(p):
        while parent[p] != p:
            p = parent[p]
        return p

    for a, b in pairs:
        first, second = sorted((find(a), find(b)))
        parent[second] = first
    groups = defaultdict(list)
    for p in paths:
        groups[find(p)].append(p)
    return groups


def assign_folds(records, groups):
    """Give every group one fold, balancing good images and each defect type."""
    by_path = {r["path"]: r for r in records}
    rng = random.Random(SEED)
    order = sorted(groups)
    rng.shuffle(order)
    # Groups with official test images go first, then larger groups, which are harder to place.
    order.sort(key=lambda g: (all(by_path[p]["source"] == "train" for p in groups[g]), -len(groups[g])))
    per_type, per_label = Counter(), Counter()
    for g in order:
        members = [by_path[p] for p in groups[g]]
        key = min(members, key=lambda r: r["source"])  # 'test' sorts before 'train'
        fold = min(range(FOLDS), key=lambda f: (per_type[f, key["source"], key["type"]],
                                                per_label[f, key["source"], key["label"]], f))
        for r in members:
            r["group"], r["fold"] = g, fold
            per_type[fold, r["source"], r["type"]] += 1
            per_label[fold, r["source"], r["label"]] += 1
    tested = {r["group"] for r in records if r["source"] == "test"}
    for r in records:
        r["linked_to_test"] = r["source"] == "train" and r["group"] in tested


def role(record, test_fold):
    """What an image is used for in one round of the supervised cross-validation."""
    if record["fold"] == test_fold:
        if record["source"] == "test":
            return "test"
        # Official training images are never tested. A copy of a test image is left out entirely.
        return "unused" if record["linked_to_test"] else "train"
    return "validation" if record["fold"] == (test_fold + 1) % FOLDS else "train"


def verify(records):
    for r in records:
        roles = [role(r, k) for k in range(FOLDS)]
        assert roles.count("test") == (r["source"] == "test"), r["path"]
    for k in range(FOLDS):
        used = defaultdict(set)
        for r in records:
            if role(r, k) != "unused":
                used[r["group"]].add(role(r, k))
        assert all(len(v) == 1 for v in used.values()), "a duplicate group is in more than one part"
        tested = {r["type"] for r in records if role(r, k) == "test"}
        assert tested == {r["type"] for r in records if r["source"] == "test"}, "a fold misses a defect type"


def split(args):
    if not INVENTORY.exists():
        sys.exit("Run the check step first.")
    inventory = json.loads(INVENTORY.read_text())
    records = sorted(inventory["images"], key=lambda r: r["path"])
    paths = [r["path"] for r in records]
    manual = confirmed_pairs(set(paths))
    groups = make_groups(paths, [tuple(p) for p in inventory["automatic_pairs"]] + manual)
    assign_folds(records, groups)
    verify(records)

    SPLITS.mkdir(exist_ok=True)
    output = SPLITS / "hazelnut_supervised_cv.csv"
    columns = ["path", "label", "type", "source", "group", "fold", "linked_to_test", "sha256"]
    with open(output, "w", newline="") as file:
        writer = csv.DictWriter(file, columns, extrasaction="ignore", lineterminator="\n")
        writer.writeheader()
        writer.writerows(records)

    print("Images in each round (good + defective)\n  round        train   validation         test  not used")
    rounds = []
    for k in range(FOLDS):
        counts = Counter((role(r, k), r["label"]) for r in records)
        cells = {part: [counts[part, "good"], counts[part, "defective"]]
                 for part in ("train", "validation", "test", "unused")}
        rounds.append(cells)
        print(f"  {k + 1:>5}" + "".join(f"{f'{cells[p][0]} + {cells[p][1]}':>13}" for p in ("train", "validation", "test"))
              + f"{sum(cells['unused']):>10}")
    print("\nDefect types in each test fold")
    for k in range(FOLDS):
        kinds = Counter(r["type"] for r in records if role(r, k) == "test")
        print(f"  {k + 1:>5}  " + ", ".join(f"{t} {n}" for t, n in sorted(kinds.items())))
    metadata = {"protocol": "B: supervised cross-validation. Not the official MVTec AD protocol.",
                "seed": SEED, "folds": FOLDS, "rounds": rounds,
                "roles": "round k tests fold k and validates on fold k+1; see role() in data_prep/hazelnut.py",
                "automatic_duplicate_pairs": inventory["automatic_pairs"], "confirmed_duplicate_pairs": manual,
                "archive": json.loads(ARCHIVE_INFO.read_text()) if ARCHIVE_INFO.exists() else None,
                "split_file_sha256": sha256(output)}
    (SPLITS / "hazelnut_supervised_cv.json").write_text(json.dumps(metadata, indent=2) + "\n")
    print(f"\nSaved {output.relative_to(PROJECT)}\nSplit fingerprint: {metadata['split_file_sha256'][:16]}")
    print("Every official test image is tested exactly once, and no duplicate group is divided. Split PASSED.")
    return 0


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    commands = parser.add_subparsers(dest="command", required=True)
    layout = commands.add_parser("structure", help="verify the folders and file names")
    layout.add_argument("--archive", type=Path, help="also record the checksum of the downloaded archive")
    layout.set_defaults(run=structure)
    commands.add_parser("check", help="check the images and look for duplicates").set_defaults(run=check)
    commands.add_parser("split", help="save the cross-validation folds").set_defaults(run=split)
    args = parser.parse_args()
    return args.run(args)


if __name__ == "__main__":
    sys.exit(main())
