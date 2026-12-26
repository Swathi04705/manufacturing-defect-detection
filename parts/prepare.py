"""Prepare the metal nut and screw images: verify them, look for repeated parts and save the lists.

    python parts/prepare.py structure metal_nut    compare folders and counts with the published dataset
    python parts/prepare.py check metal_nut        open every image and mask, and measure the hook direction
    python parts/prepare.py repeats metal_nut      look for several photos of the same part
    python parts/prepare.py split metal_nut        save the lists for training, testing and calibration

The same steps work with 'screw'. The images are only read. Nothing here downloads or trains anything.
"""
import argparse
import csv
import json
import sys
from collections import Counter, defaultdict
from itertools import combinations
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

from products import PRODUCTS, PROJECT, QuarterTurns, draw_sheet, list_images, sha256  # first: it sets the import paths
import torch
from hazelnut import FOLDS, NEAR_IDENTICAL, SEED, assign_folds, make_groups, pixel_differences, role, verify
from same_nut import agreement

SIZE = 700            # working size for the search
KEYPOINTS = 800       # strongest surface details kept per photo
SAME_PART = 40        # agreeing details needed for a match; checked against the measured scores before the split
LARGEST_DIFFERENCE = 10  # grey levels, for near-identical photos
SECOND_PHOTOS = 40    # artificial second photos that test the search
MUST_FIND = 0.95      # share of them that must be found


def report(checks):
    for name, ok, detail in checks:
        print(f"[{'PASS' if ok else 'FAIL'}] {name}: {detail}")
    return all(ok for _, ok, _ in checks)


def finish(ok, name):
    print(f"\n{name} PASSED." if ok else f"\n{name} FAILED. Please stop and send me this output.")
    return 0 if ok else 1


# ---------------------------------------------------------------- structure

def structure(product, args):
    missing = [name for name in ("train", "test", "ground_truth") if not (product.folder / name).is_dir()]
    print(f"Folder: {product.folder}")
    if missing:
        print(f"[FAIL] Missing folders: {', '.join(missing)}")
        return finish(False, "Structure")
    records = list_images(product)
    train = Counter(r["type"] for r in records if r["source"] == "train")
    test = Counter(r["type"] for r in records if r["source"] == "test")
    masks = {f"{p.parent.name}/{p.name}" for p in (product.folder / "ground_truth").glob("*/*.png")
             if not p.name.startswith(".")}
    needed = {f"{r['type']}/{Path(r['path']).stem}_mask.png" for r in records if r["label"] == "defective"}
    ok = report([
        ("The training folder has only good images, as published", train == {"good": product.train_good}, dict(train)),
        ("The test folder has the published types and counts", test == product.test, dict(test)),
        ("Every defective image has exactly one mask", masks == needed,
         f"{len(masks)} masks, {len(needed - masks)} missing, {len(masks - needed)} unexpected")])
    if args.archive:
        archive = args.archive.expanduser()
        if not archive.is_file():
            print(f"Note: {archive} was not found, so no archive checksum was recorded.")
        else:
            info = {"file": archive.name, "bytes": archive.stat().st_size, "sha256": sha256(archive)}
            product.results.mkdir(parents=True, exist_ok=True)
            (product.results / "archive.json").write_text(json.dumps(info, indent=2) + "\n")
            print(f"Archive checksum recorded: {info['bytes'] / 1e6:.0f} MB, SHA-256 {info['sha256']}")
    return finish(ok, "Structure")


# ---------------------------------------------------------------- check

def part_area(picture):
    """The part without its background, as a mask of 0 and 1. The holes of the part are filled."""
    smooth = cv2.GaussianBlur(picture, (0, 0), 2).astype(np.float32)
    edge = max(4, len(picture) // 40)
    # The light may be uneven, so the background is estimated from all four corners and blended in between.
    corners = [[np.median(smooth[y, x].reshape(-1, 3), axis=0) for x in (slice(edge), slice(-edge, None))]
               for y in (slice(edge), slice(-edge, None))]
    across = np.linspace(0, 1, len(picture), dtype=np.float32)[:, None]
    top, bottom = [(1 - across) * left + across * right for left, right in corners]
    background = (1 - across)[:, None] * top + across[:, None] * bottom
    different = (np.abs(smooth - background).max(axis=2) > 25).astype(np.uint8)
    different = cv2.morphologyEx(different, cv2.MORPH_CLOSE, np.ones((9, 9), np.uint8))
    outlines, _ = cv2.findContours(different, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    area = np.zeros(picture.shape[:2], np.uint8)
    if outlines:
        cv2.drawContours(area, [max(outlines, key=cv2.contourArea)], -1, 1, -1)
    return area


def hook_direction(area):
    """Which way the hooks lean, and the angle of the nut within a quarter turn.

    Going round the nut, the outline rises slowly along one side of a hook and drops quickly at the other. The
    steepest steps are therefore all outwards or all inwards. The sign of the first number tells which. It does not
    depend on the nut's angle, and mirroring the picture reverses it.
    """
    area = np.pad(area, 2)  # the outline must end inside the picture
    y, x = np.nonzero(area)
    if len(y) < 100:
        return 0.0, 0.0
    angles = np.linspace(0, 2 * np.pi, 720, endpoint=False)
    reach = np.arange(0, max(area.shape))
    rows = np.clip((y.mean() + np.sin(angles)[:, None] * reach).round().astype(int), 0, area.shape[0] - 1)
    columns = np.clip((x.mean() + np.cos(angles)[:, None] * reach).round().astype(int), 0, area.shape[1] - 1)
    radius = (area[rows, columns] * reach).max(axis=1).astype(np.float64)
    steps = np.roll(radius, -4) - np.roll(radius, 4)
    lean = float((steps ** 3).mean() / (steps ** 2).mean() ** 1.5) if steps.any() else 0.0
    return lean, float(np.degrees(np.angle((radius * np.exp(4j * angles)).sum())) / 4 % 90)


def check_hooks(product, records, areas):
    """Good nuts must lean one way and flipped nuts the other. Otherwise the augmentation plan is wrong."""
    for r, area in zip(records, areas):
        r["hooks"], r["angle"] = hook_direction(area)
    usual = np.sign(np.median([r["hooks"] for r in records if r["source"] == "train"]))
    print("\nHook direction, positive means the usual way (lowest, middle, highest)")
    for name in ["train/good"] + [f"test/{kind}" for kind in product.test]:
        values = [usual * r["hooks"] for r in records if r["path"].startswith(name + "/")]
        print(f"    {name:<14}{min(values):>7.2f}{np.median(values):>7.2f}{max(values):>7.2f}   "
              f"usual way {sum(v > 0 for v in values)} of {len(values)}")
    angles = np.histogram([r["angle"] for r in records if r["source"] == "train"], bins=6, range=(0, 90))[0]
    print(f"    Angles of the good training nuts, in steps of 15 degrees up to 90: {angles.tolist()} photos")
    unusual = [r for r in records if (usual * r["hooks"] > 0) == (r["type"] == "flip")]
    wrong = [r["path"] for r in unusual if r["type"] in ("good", "flip")]
    print(f"    Other defective nuts with an unusual direction: {[r['path'] for r in unusual if r['path'] not in wrong] or 'none'}")
    doubtful = sorted((r for r in records if r["type"] != "flip"), key=lambda r: usual * r["hooks"])[:9]
    flips = [r for r in records if r["type"] == "flip"][:9]
    draw_sheet([(product.folder / r["path"], f"{r['path']}\ndirection {usual * r['hooks']:.2f}") for r in doubtful + flips],
               product.results / "hook_direction.jpg", 6)
    return ("Hooks lean one way on every good nut, and the other way on every flip", not wrong,
            f"{len(wrong)} exceptions {wrong[:12] or ''}")


def check(product, args):
    records, small, areas, broken = list_images(product), [], [], []
    product.results.mkdir(parents=True, exist_ok=True)
    for number, r in enumerate(records, 1):
        try:
            with Image.open(product.folder / r["path"]) as image:
                size, picture = image.size, image.convert("RGB")
        except OSError as error:
            broken.append(f"{r['path']}: {error}")
            continue
        r["sha256"] = sha256(product.folder / r["path"])
        if size != (product.side, product.side):
            broken.append(f"{r['path']}: size {size}")
        small.append(np.asarray(picture.convert("L").resize((64, 64), Image.Resampling.BOX), dtype=np.float32))
        areas.append(part_area(np.array(picture.resize((350, 350), Image.Resampling.BOX))))
        if r["label"] == "defective":
            try:
                with Image.open(product.folder / "ground_truth" / r["type"] / f"{Path(r['path']).stem}_mask.png") as mask:
                    if mask.size != size or mask.convert("L").getextrema()[1] == 0:
                        broken.append(f"{r['path']}: mask is empty or has another size")
            except OSError as error:
                broken.append(f"{r['path']}: {error}")
        if number % 100 == 0:
            print(f"    read {number} of {len(records)}", flush=True)
    checks = [("Every image and mask opens and has the published size", not broken, broken or f"{len(records)} images")]
    if not broken and product.name == "metal_nut":
        checks.append(check_hooks(product, records, areas))
    print()
    ok = report(checks)
    if ok:
        # A thin part fills little of the photo, so a small average is not enough: no spot may differ clearly either.
        identical = [[records[i]["path"], records[j]["path"]]
                     for i, j in np.argwhere(pixel_differences(np.stack(small)) < NEAR_IDENTICAL)
                     if np.abs(small[i] - small[j]).max() < LARGEST_DIFFERENCE]
        print(f"Near-identical pairs of photos: {len(identical)} {identical[:10] or ''}")
        by_type = defaultdict(list)
        for r in records:
            by_type[r["source"], r["type"]].append(r)
        draw_sheet([(product.folder / r["path"], r["path"]) for _, members in sorted(by_type.items(), reverse=True)
                    for r in members[::max(1, len(members) // 6)][:6]], product.results / "overview.jpg", 6)
        if product.name == "metal_nut":
            draw_augmented(product, records)
        (product.results / "inventory.json").write_text(json.dumps({"images": records, "identical": identical}, indent=1))
        print(f"Look at the pictures in {product.results}")
    return finish(ok, "Check")


def draw_augmented(product, records):
    """The first column is the photo. The others are what training may turn it into."""
    torch.manual_seed(SEED)
    items = []
    for kind in ("good", "good", "flip", "scratch"):
        used = {caption for _, caption in items}
        r = next(r for r in records if r["type"] == kind and r["path"] not in used)
        with Image.open(product.folder / r["path"]) as image:
            picture = torch.from_numpy(np.array(image.convert("RGB").resize((224, 224)))).permute(2, 0, 1)
        items.append((picture.permute(1, 2, 0).numpy(), r["path"]))
        items += [(QuarterTurns(0.1, 0.1)(picture).permute(1, 2, 0).numpy(), "for training") for _ in range(5)]
    draw_sheet(items, product.results / "augmentation.jpg", 6)


# ---------------------------------------------------------------- repeated parts

def details(picture, defect, sift, contrast):
    """Positions and descriptions of surface details, without the outline and the defect."""
    area = cv2.erode(part_area(picture), np.ones((9, 9), np.uint8))
    if defect is not None:
        area[cv2.dilate(defect, np.ones((31, 31), np.uint8)) > 0] = 0
    grey = contrast.apply(cv2.cvtColor(picture, cv2.COLOR_RGB2GRAY))
    points, descriptions = sift.detectAndCompute(grey, area)
    if descriptions is None or len(points) < 10:
        return None
    descriptions = np.sqrt(descriptions / np.maximum(descriptions.sum(1, keepdims=True), 1e-9))
    return np.float32([p.pt for p in points]), descriptions


def second_photo(picture, generator):
    """An artificial second photo of the same part: turned, slightly moved and with different light."""
    centre = SIZE / 2 + generator.uniform(-8, 8, 2)
    turn = cv2.getRotationMatrix2D(tuple(centre), generator.uniform(0, 360), generator.uniform(0.97, 1.03))
    turned = cv2.warpAffine(picture, turn, (SIZE, SIZE), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
    slope = np.linspace(-1, 1, SIZE)[None, :, None] * generator.uniform(-0.2, 0.2)
    light = turned * (generator.uniform(0.85, 1.15) + slope) + generator.normal(0, 3, turned.shape)
    return np.clip(light, 0, 255).astype(np.uint8)


def compare_photos(product, records):
    """Agreeing details of every pair of photos, and of the artificial second photos."""
    sift = cv2.SIFT_create(nfeatures=KEYPOINTS, contrastThreshold=0.01, edgeThreshold=20)
    contrast, matcher = cv2.createCLAHE(3, (8, 8)), cv2.BFMatcher()
    generator = np.random.default_rng(SEED)
    training = [r["path"] for r in records if r["source"] == "train"]
    chosen = {training[i] for i in generator.choice(len(training), SECOND_PHOTOS, replace=False)}
    print(f"Reading the surface details of {len(records)} photos")
    found, second = {}, []
    for r in records:
        with Image.open(product.folder / r["path"]) as image:
            picture = np.array(image.convert("RGB").resize((SIZE, SIZE), Image.Resampling.LANCZOS))
        # Defects are left out, so two parts never match because of them. A flip mask covers the whole nut.
        defect = None
        if r["label"] == "defective" and r["type"] != "flip":
            with Image.open(product.folder / "ground_truth" / r["type"] / f"{Path(r['path']).stem}_mask.png") as image:
                defect = np.array(image.convert("L").resize((SIZE, SIZE), Image.Resampling.NEAREST))
        found[r["path"]] = details(picture, defect, sift, contrast)
        if r["path"] in chosen:
            copy = details(second_photo(picture, generator), None, sift, contrast)
            second.append(agreement(found[r["path"]], copy, matcher))
    total, pairs = len(found) * (len(found) - 1) // 2, []
    print(f"Comparing {total} pairs. This takes several minutes.")
    for number, (a, b) in enumerate(combinations(found, 2), 1):
        score = agreement(found[a], found[b], matcher)
        if score:
            pairs.append((score, a, b))
        if number % max(1, total // 10) == 0:
            print(f"    {number * 100 // total}%", flush=True)
    return {"images": {r["path"]: r["sha256"] for r in records}, "second_photos": second,
            "unusable": [p for p, f in found.items() if f is None],
            "pairs": sorted(pairs, key=lambda s: (-s[0], s[1], s[2]))}


def repeats(product, args):
    records = [r for r in read_inventory(product)["images"] if product.name == "metal_nut" or r["source"] == "train"]
    path = product.results / "pair_scores.json"
    compared = json.loads(path.read_text()) if path.exists() else None
    if compared and compared["images"] == {r["path"]: r["sha256"] for r in records}:
        print("Using the pair scores measured earlier")
    else:
        compared = compare_photos(product, records)
        path.write_text(json.dumps(compared) + "\n")
    scores, second = compared["pairs"], compared["second_photos"]
    same, others = [s for s in scores if s[0] >= args.same], [s for s in scores if s[0] < args.same]
    groups = [sorted(g) for g in make_groups([r["path"] for r in records], [(a, b) for _, a, b in same]).values() if len(g) > 1]

    limits = [1, 10, 15, 20, 30, 40, 60, 100, 200, 10 ** 6]
    print("\nAgreeing details   pairs of photos   artificial second photos")
    for low, high in zip(limits, limits[1:]):
        name = f"{low} or more" if high == limits[-1] else f"{low} to {high - 1}"
        print(f"    {name:<15}{sum(low <= s[0] < high for s in scores):>15}{sum(low <= s < high for s in second):>27}")
    print(f"\nMatches at {args.same} or more: {len(same)} pairs, {len(groups)} parts, {sum(map(len, groups))} photos")
    print("Group sizes (photos: parts): " + (", ".join(
        f"{s}: {n}" for s, n in sorted(Counter(map(len, groups)).items())) or "none"))
    print(f"Photos without enough detail to compare: {compared['unusable'] or 'none'}")
    near = sum(folder_of(a) == folder_of(b) and abs(number_of(a) - number_of(b)) <= 5 for _, a, b in same)
    print(f"Matches within five file numbers of each other: {near} of {len(same)}\nParts with test photos:")
    print("\n".join(f"    {', '.join(g)}" for g in groups if any(p.startswith("test/") for p in g)) or "    none")
    (product.results / "repeats.json").write_text(json.dumps(
        {"same_part": args.same, "pairs": same, "groups": groups}, indent=1) + "\n")
    for name, pairs in (("weakest_matches", same[-18:]), ("strongest_rejected", others[:18])):
        draw_sheet([(product.folder / p, f"{i}. {p}\n{s} details") for i, (s, a, b) in enumerate(pairs, 1) for p in (a, b)],
                   product.results / f"{name}.jpg", 6)
    print(f"Look at: {product.results / 'weakest_matches.jpg'}\n         {product.results / 'strongest_rejected.jpg'}\n")
    share = float(np.mean([s >= args.same for s in second]))
    ok = report([("The search finds artificial second photos", share >= MUST_FIND,
                  f"{share:.1%} of {len(second)} (must be at least {MUST_FIND:.0%})")])
    print("Real second photos are harder to find, because the light falls differently on a turned part.\n"
          "The limit and the pictures must therefore be reviewed before the split.")
    return finish(ok, "Search")


def folder_of(path):
    return path.rsplit("/", 1)[0]


def number_of(path):
    return int(Path(path).stem)


def read_inventory(product):
    path = product.results / "inventory.json"
    if not path.exists():
        sys.exit("Run the check step first.")
    return json.loads(path.read_text())


# ---------------------------------------------------------------- split

def write_list(path, records, columns):
    path.parent.mkdir(exist_ok=True)
    with open(path, "w", newline="") as file:
        writer = csv.DictWriter(file, columns, extrasaction="ignore", lineterminator="\n")
        writer.writeheader()
        writer.writerows(records)
    print(f"Saved {path.relative_to(PROJECT)}, fingerprint {sha256(path)[:16]}")


def split(product, args):
    if any(product.results.glob("*/**/*.pt")):
        sys.exit("Stopped: models already exist for this product, so its lists stay as they are.")
    inventory = read_inventory(product)
    if not (product.results / "repeats.json").exists():
        sys.exit("Run the repeats step first.")
    found = json.loads((product.results / "repeats.json").read_text())
    records = sorted(inventory["images"], key=lambda r: r["path"])
    pairs = [tuple(p) for p in inventory["identical"]] + [(a, b) for _, a, b in found["pairs"]]
    if args.blocks:
        ordered = [r["path"] for r in records]
        pairs += [(a, b) for a, b in zip(ordered, ordered[1:]) if folder_of(a) == folder_of(b)
                  and number_of(a) // args.blocks == number_of(b) // args.blocks]
    groups = make_groups([r["path"] for r in records], pairs)
    assign_folds(records, groups)
    verify(records)

    # Calibration: the good training images of the first fold. The others fill the decision memory.
    calibration = [{**r, "use": "left out" if r["linked_to_test"] else "calibration" if r["fold"] == 0 else "memory"}
                   for r in records if r["source"] == "train"]
    uses = {use: {r["group"] for r in calibration if r["use"] == use} for use in ("memory", "calibration")}
    assert not uses["memory"] & uses["calibration"], "a part is in both the memory and the calibration images"
    counts = Counter(r["use"] for r in calibration)
    share = counts["calibration"] / (counts["calibration"] + counts["memory"])
    checks = [("Memory and calibration share no part", True, dict(counts)),
              ("Calibration has 15% to 25% of the good images", 0.15 <= share <= 0.25, f"{share:.1%}")]
    if product.name == "metal_nut":
        print("Images in each round (good + defective)\n  round        train   validation         test  not used")
        for k in range(FOLDS):
            c = Counter((role(r, k), r["label"]) for r in records)
            print(f"  {k + 1:>5}" + "".join(f"{f'{c[p, 'good']} + {c[p, 'defective']}':>13}" for p in ("train", "validation", "test"))
                  + f"{c['unused', 'good']:>10}")
        tested = [Counter(r["type"] for r in records if role(r, k) == "test") for k in range(FOLDS)]
        print("\nTypes in each test fold")
        for k, kinds in enumerate(tested, 1):
            print(f"  {k:>5}  " + ", ".join(f"{t} {n}" for t, n in sorted(kinds.items())))
        spread = {t: (min(c[t] for c in tested), max(c[t] for c in tested)) for t in product.test}
        checks.append(("Every type is spread over the test folds", all(a >= 2 and b <= 8 for a, b in spread.values()), spread))
    print()
    ok = report(checks)
    if ok:
        write_list(product.calibration_file, calibration, ["path", "use", "group", "sha256"])
        if product.name == "metal_nut":
            write_list(product.split_file, records, ["path", "label", "type", "source", "group", "fold", "linked_to_test", "sha256"])
        archive = product.results / "archive.json"
        (PROJECT / "splits" / f"{product.name}_lists.json").write_text(json.dumps(
            {"seed": SEED, "folds": FOLDS, "same_part": found["same_part"], "blocks": args.blocks,
             "repeated_parts": [g for g in groups.values() if len(g) > 1],
             "archive": json.loads(archive.read_text()) if archive.exists() else None}, indent=1) + "\n")
        print("These lists become final when you approve their fingerprints.")
    return finish(ok, "Split")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    steps = {"structure": structure, "check": check, "repeats": repeats, "split": split}
    parser.add_argument("step", choices=steps)
    parser.add_argument("product", choices=PRODUCTS)
    parser.add_argument("--archive", type=Path, help="structure: also record the checksum of the downloaded archive")
    parser.add_argument("--same", type=int, default=SAME_PART, help="repeats: agreeing details needed for a match")
    parser.add_argument("--blocks", type=int, default=0, help="split: keep this many neighbouring file numbers together")
    args = parser.parse_args()
    return steps[args.step](PRODUCTS[args.product], args)


if __name__ == "__main__":
    sys.exit(main())
