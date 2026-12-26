"""Find photographs of the same hazelnut, at any rotation, so that they stay together in the split.

Run it after `hazelnut.py check` and before `hazelnut.py split`. It reads the images, writes the
matches to data_prep/confirmed_duplicates.csv and trains nothing.

It compares local shell details (SIFT keypoints) and counts how many agree on one consistent
rotation, shift and scale. Defect areas are ignored: two nuts are not the same because both are printed.
"""
import csv
import json
import sys
from collections import Counter
from itertools import combinations

import cv2
import numpy as np
from PIL import Image, ImageDraw

from hazelnut import CATEGORY, CONFIRMED, INVENTORY, RESULTS, make_groups

SIZE = 512          # working image size
KEYPOINTS = 800     # strongest details kept per image
SAME_NUT = 12       # agreeing details needed for an automatic match
UNCERTAIN = 7       # from here up to SAME_NUT, pairs are only shown for review


def details(record, sift, contrast):
    """Positions and descriptions of the shell details in one image."""
    with Image.open(CATEGORY / record["path"]) as image:
        picture = np.array(image.convert("RGB").resize((SIZE, SIZE), Image.Resampling.LANCZOS))
    nut = ((picture[..., 0].astype(int) - picture[..., 2]) > 25).astype(np.uint8) * 255
    nut = cv2.morphologyEx(nut, cv2.MORPH_CLOSE, np.ones((19, 19), np.uint8))
    nut = cv2.erode(nut, np.ones((19, 19), np.uint8))  # leaves out the outline
    if record["label"] == "defective":
        name = record["path"].rsplit("/", 1)[-1].replace(".png", "_mask.png")
        with Image.open(CATEGORY / "ground_truth" / record["type"] / name) as image:
            defect = np.array(image.convert("L").resize((SIZE, SIZE), Image.Resampling.NEAREST))
        nut[cv2.dilate(defect, np.ones((31, 31), np.uint8)) > 0] = 0
    grey = contrast.apply(cv2.cvtColor(picture, cv2.COLOR_RGB2GRAY))
    points, descriptions = sift.detectAndCompute(grey, nut)
    if descriptions is None or len(points) < 10:
        return None
    descriptions = np.sqrt(descriptions / np.maximum(descriptions.sum(1, keepdims=True), 1e-9))
    return np.float32([p.pt for p in points]), descriptions


def agreement(first, second, matcher):
    """Number of details that agree on one rotation, shift and mild change of shape."""
    if first is None or second is None:
        return 0
    matches = [a for a, b in matcher.knnMatch(first[1], second[1], k=2) if a.distance < 0.85 * b.distance]
    if len(matches) < UNCERTAIN:
        return 0
    source = first[0][[m.queryIdx for m in matches]]
    target = second[0][[m.trainIdx for m in matches]]
    cv2.setRNGSeed(42)
    transform, inliers = cv2.estimateAffine2D(source, target, ransacReprojThreshold=8, maxIters=3000)
    if transform is None:
        return 0
    stretch = np.linalg.svd(transform[:, :2])[1]
    if np.linalg.det(transform[:, :2]) <= 0 or stretch[1] < 0.6 or stretch[0] > 1.6:
        return 0  # mirrored or badly distorted, so not a real photograph of the same nut
    return len({tuple(p) for p in target[inliers.ravel() > 0].round()})


def draw(pairs, output):
    side, text = 250, 20
    sheet = Image.new("RGB", (2 * (2 * side + 20), max(1, -(-len(pairs) // 2)) * (side + text)), "white")
    pen = ImageDraw.Draw(sheet)
    for index, (score, a, b) in enumerate(pairs):
        x, y = index % 2 * (2 * side + 20), index // 2 * (side + text)
        pen.text((x + 4, y + 4), f"{index + 1}. {a}  |  {b}  |  {score} details", fill="black")
        for offset, name in enumerate((a, b)):
            with Image.open(CATEGORY / name) as image:
                sheet.paste(image.convert("RGB").resize((side - 4, side - 4)), (x + offset * side, y + text))
    sheet.save(output)


def main():
    if not INVENTORY.exists():
        sys.exit("Run `hazelnut.py check` first.")
    records = json.loads(INVENTORY.read_text())["images"]
    paths = [r["path"] for r in records]
    sift = cv2.SIFT_create(nfeatures=KEYPOINTS, contrastThreshold=0.01, edgeThreshold=20)
    contrast = cv2.createCLAHE(3, (8, 8))
    print(f"Reading the shell details of {len(records)} images")
    found = [details(r, sift, contrast) for r in records]
    unusable = [p for p, f in zip(paths, found) if f is None]

    total = len(paths) * (len(paths) - 1) // 2
    print(f"Comparing {total} pairs. This takes several minutes.")
    matcher, scores = cv2.BFMatcher(), []
    for number, (i, j) in enumerate(combinations(range(len(paths)), 2), 1):
        scores.append((agreement(found[i], found[j], matcher), paths[i], paths[j]))
        if number % max(1, total // 10) == 0:
            print(f"    {number * 100 // total}%", flush=True)
    scores.sort(key=lambda s: (-s[0], s[1], s[2]))
    same = [s for s in scores if s[0] >= SAME_NUT]
    uncertain = [s for s in scores if UNCERTAIN <= s[0] < SAME_NUT]

    # Lines added by hand are kept. Lines written by an earlier run of this script are replaced.
    manual = []
    if CONFIRMED.exists():
        with open(CONFIRMED, newline="") as file:
            manual = [r for r in csv.DictReader(file) if r.get("found_by") != "same_nut.py"]
    with open(CONFIRMED, "w", newline="") as file:
        writer = csv.writer(file, lineterminator="\n")
        writer.writerow(["image_a", "image_b", "found_by"])
        writer.writerows([r["image_a"], r["image_b"], r.get("found_by") or "manual"] for r in manual)
        writer.writerows([a, b, "same_nut.py"] for _, a, b in same)

    pairs = [(a, b) for _, a, b in same] + [(r["image_a"], r["image_b"]) for r in manual]
    groups = [sorted(g) for g in make_groups(paths, pairs).values() if len(g) > 1]
    folder = {r["path"]: r["source"] + "/" + r["type"] for r in records}
    crossing = [g for g in groups if len({p.split("/")[0] for p in g}) > 1]
    print("\nAgreeing details per pair (number of pairs): " + ", ".join(
        f"{s}: {n}" for s, n in sorted(Counter(min(s[0], 30) for s in scores).items()) if s) + "  (30 means 30 or more)")
    print(f"Same-nut pairs: {len(same)}, uncertain pairs: {len(uncertain)}, manual pairs: {len(manual)}")
    print(f"Images without enough detail to compare: {unusable or 'none'}")
    print(f"Nuts photographed more than once: {len(groups)}, covering {sum(map(len, groups))} images")
    print("Group sizes (images: groups): " + ", ".join(
        f"{s}: {n}" for s, n in sorted(Counter(map(len, groups)).items())))
    print(f"Nuts that appear in both official folders, train and test: {len(crossing)}")
    print("Nuts with test images (all their images are listed):")
    for g in groups:
        if any(p.startswith("test/") for p in g):
            print(f"    {', '.join(g)}")
    (RESULTS / "same_nut.json").write_text(json.dumps(
        {"settings": {"size": SIZE, "keypoints": KEYPOINTS, "same_nut": SAME_NUT, "opencv": cv2.__version__},
         "groups": groups, "pairs": same, "uncertain": uncertain,
         "types": {p: folder[p] for g in groups for p in g}}, indent=1))
    # The weakest matches and the strongest rejected pairs show whether the limit is in the right place.
    draw(same[-20:], RESULTS / "weakest_matches.jpg")
    draw([s for s in scores if s[0] < SAME_NUT][:20], RESULTS / "strongest_rejected.jpg")
    print(f"\nSaved {CONFIRMED}\nLook at: {RESULTS / 'weakest_matches.jpg'}\n         "
          f"{RESULTS / 'strongest_rejected.jpg'}\n\nSame-nut search FINISHED.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
