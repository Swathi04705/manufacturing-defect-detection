"""The five-fold split for the screw classifier, which was added after the PatchCore test.

    python parts/screw_split.py repeats       look for photos of one screw among the test photos and between test and training
    python parts/screw_split.py split         save the split for training, validation and testing

The first search covered only the training photos. This one adds every pair with a test photo, with the same method and
the same limit. Only new files are written: PatchCore's calibration list and results stay as they are.
"""
import argparse
import json
import sys
from collections import Counter

from products import PRODUCTS, PROJECT, sha256  # first: it sets the import paths
import numpy as np
from hazelnut import FOLDS, SEED, assign_folds, make_groups, role, verify
import review_repeats
from prepare import compare_photos, finish, read_inventory, report, write_list

PRODUCT = PRODUCTS["screw"]
FOLDER = PRODUCT.results / "classifier_split"
PAIRS = FOLDER / "pair_texture.json"
SAME = 0.89        # the limit that was approved for the training photos
CANDIDATES = 5000  # pairs with a test photo and the most agreeing details


def tested(pair):
    return any(path.startswith("test/") for path in pair[1:3])


def repeats(args):
    images = read_inventory(PRODUCT)["images"]
    if PAIRS.exists():
        print("Using the pairs measured earlier")
        measured = json.loads(PAIRS.read_text())
    else:
        compared = compare_photos(PRODUCT, images)
        compared["pairs"] = [p for p in compared["pairs"] if tested(p)]
        review_repeats.CANDIDATES = CANDIDATES
        measured = review_repeats.measure(PRODUCT, compared)
        FOLDER.mkdir(parents=True, exist_ok=True)
        PAIRS.write_text(json.dumps(measured) + "\n")
    pairs, control = measured["pairs"], measured["second_photos"]
    print("\nTexture agreement   pairs with a test photo   artificial second photos")
    steps = [0, 0.5, 0.6, 0.7, 0.75, 0.8, 0.83, 0.85, 0.87, 0.89, 0.91, 0.95, 1.01]
    for low, high in zip(steps, steps[1:]):
        print(f"    {low:.2f} to {min(high, 1):.2f}{sum(low <= p[0] < high for p in pairs):>23}"
              f"{sum(low <= c < high for c in control):>27}")
    print("\nThe 25 most similar pairs (texture, details):")
    for value, a, b, details in pairs[:25]:
        print(f"    {value:.3f}{details:>5}  {a}  {b}")
    print(f"\nSame screw at {SAME} or more: {sum(p[0] >= SAME for p in pairs)} pairs")
    review_repeats.draw(PRODUCT, pairs[:12], FOLDER / "most_similar.jpg")
    print(f"Look at {FOLDER / 'most_similar.jpg'}")
    found = float(np.mean([c >= SAME for c in control]))
    return finish(report([("The search finds artificial second photos", found >= 0.95, f"{found:.1%} (must be at least 95%)")]), "Search")


def split(args):
    if any((PRODUCT.results / name).exists() for name in ("five_fold", "unseen")):
        sys.exit("Stopped: training has already started, so the split stays as it is.")
    if not PAIRS.exists():
        sys.exit("Run the repeats step first.")
    inventory, measured = read_inventory(PRODUCT), json.loads(PAIRS.read_text())
    records = sorted(inventory["images"], key=lambda r: r["path"])
    if measured["images"] != {r["path"]: r["sha256"] for r in records}:
        sys.exit("Stopped: the search was made with other photos.")
    earlier = json.loads((PRODUCT.results / "repeats.json").read_text())["pairs"]
    same = [p for p in measured["pairs"] if p[0] >= SAME]
    pairs = [tuple(p) for p in inventory["identical"]] + [(p[1], p[2]) for p in earlier + same]
    groups = make_groups([r["path"] for r in records], pairs)
    assign_folds(records, groups)
    verify(records)

    print("Images in each round (good + defective)\n  round        train   validation         test  not used")
    for k in range(FOLDS):
        c = Counter((role(r, k), r["label"]) for r in records)
        cells = [f"{c[part, 'good']} + {c[part, 'defective']}" for part in ("train", "validation", "test")]
        print(f"  {k + 1:>5}" + "".join(f"{cell:>13}" for cell in cells) + f"{c['unused', 'good']:>10}")
    folds = [Counter(r["type"] for r in records if role(r, k) == "test") for k in range(FOLDS)]
    spread = {kind: (min(c[kind] for c in folds), max(c[kind] for c in folds)) for kind in PRODUCT.test}
    repeated = [g for g in groups.values() if len(g) > 1]
    print(f"\nScrews with several photos: {len(repeated)}")
    print("\n".join(f"    {', '.join(sorted(g))}" for g in repeated) + "\n")
    ok = report([("Every type is spread over the test folds", all(a >= 2 and b <= 10 for a, b in spread.values()), spread),
                 ("No screw has two roles in a round", True, "checked for all five rounds")])
    if ok:
        write_list(PRODUCT.split_file, records, ["path", "label", "type", "source", "group", "fold", "linked_to_test", "sha256"])
        (FOLDER / "split.json").write_text(json.dumps(
            {"seed": SEED, "folds": FOLDS, "same_part": f"texture agreement of at least {SAME}",
             "repeated_parts": repeated, "fingerprint": sha256(PRODUCT.split_file)[:16]}, indent=1) + "\n")
        print("The split becomes final when you approve its fingerprint.")
    return finish(ok, "Split")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    steps = {"repeats": repeats, "split": split}
    parser.add_argument("step", choices=steps)
    args = parser.parse_args()
    sys.exit(steps[args.step](args))
