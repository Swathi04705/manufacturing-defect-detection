"""Decide which matched photos really show the same part, by comparing their fine surface texture.

    python parts/review_repeats.py metal_nut                measure, print the table and draw the pictures
    python parts/review_repeats.py metal_nut --same 0.55 --same-flips 0.67    also save the matches for the split

Run it after `prepare.py repeats`. That search counts agreeing details, but parts from one tool share their shape and
tool marks, so different parts can agree as well. Here the second photo of each candidate pair is laid over the
first one, and small tiles of fine texture are compared. Only the same part has the same texture everywhere.
It reads the images and trains nothing.
"""
import argparse
import json
import sys
from collections import Counter

import cv2
import numpy as np
from PIL import Image, ImageDraw

from products import PRODUCTS  # first: it sets the import paths
from hazelnut import SEED, make_groups
from prepare import KEYPOINTS, SIZE, details, second_photo

CANDIDATES = 2500     # pairs with the most agreeing details
TILE, REACH = 40, 6   # size of a tile and the shift that is allowed, in pixels
STEPS = np.arange(0, 1.01, 0.05)


def load(product, path):
    with Image.open(product.folder / path) as image:
        return np.array(image.convert("RGB").resize((SIZE, SIZE), Image.Resampling.LANCZOS))


def texture(picture):
    """Fine texture only: shape, shading and brightness are removed."""
    grey = cv2.cvtColor(picture, cv2.COLOR_RGB2GRAY).astype(np.float32)
    fine = cv2.GaussianBlur(grey, (0, 0), 1) - cv2.GaussianBlur(grey, (0, 0), 4)
    return fine / (np.sqrt(cv2.GaussianBlur(fine * fine, (0, 0), 8)) + 1)


def lay_over(first, second, matcher):
    """The turn and shift that lays the second photo over the first, or None."""
    if first is None or second is None:
        return None
    matches = [a for a, b in matcher.knnMatch(second[1], first[1], k=2) if a.distance < 0.85 * b.distance]
    if len(matches) < 6:
        return None
    cv2.setRNGSeed(SEED)
    transform, _ = cv2.estimateAffinePartial2D(second[0][[m.queryIdx for m in matches]], first[0][[m.trainIdx for m in matches]],
                                               ransacReprojThreshold=5, maxIters=3000)
    if transform is None or not 0.8 < np.hypot(*transform[:, 0]) < 1.25:
        return None
    return transform


def tile_positions(found):
    """Tiles that lie on the part and hold several surface details."""
    corners = Counter((int(x) // TILE * TILE, int(y) // TILE * TILE) for x, y in found[0])
    return [(x, y) for (x, y), n in corners.items()
            if n >= 3 and REACH <= min(x, y) and max(x, y) + TILE + REACH <= SIZE]


def likeness(first, second, positions, transform):
    """Middle value of the best agreement of each tile: near 1 for one part, much lower for two."""
    if transform is None or len(positions) < 5:
        return 0.0
    moved = cv2.warpAffine(second, transform, (SIZE, SIZE), flags=cv2.INTER_LINEAR)
    return float(np.median([cv2.matchTemplate(moved[y - REACH:y + TILE + REACH, x - REACH:x + TILE + REACH],
                                              first[y:y + TILE, x:x + TILE], cv2.TM_CCOEFF_NORMED).max()
                            for x, y in positions]))


def measure(product, compared):
    sift = cv2.SIFT_create(nfeatures=KEYPOINTS, contrastThreshold=0.01, edgeThreshold=20)
    contrast, matcher = cv2.createCLAHE(3, (8, 8)), cv2.BFMatcher()
    candidates = compared["pairs"][:CANDIDATES]
    paths = sorted({p for _, a, b in candidates for p in (a, b)})
    print(f"Reading {len(paths)} photos")
    found, fine, places = {}, {}, {}
    for path in paths:
        picture = load(product, path)
        found[path], fine[path] = details(picture, None, sift, contrast), texture(picture)
        places[path] = tile_positions(found[path]) if found[path] else []
    print(f"Comparing the texture of {len(candidates)} candidate pairs. This takes a few minutes.")
    pairs = []
    for number, (score, a, b) in enumerate(candidates, 1):
        value = likeness(fine[a], fine[b], places[a], lay_over(found[a], found[b], matcher))
        pairs.append([round(value, 4), a, b, score])
        if number % 500 == 0:
            print(f"    {number} of {len(candidates)}", flush=True)
    generator, control = np.random.default_rng(SEED), []
    for path in generator.choice(paths, min(40, len(paths)), replace=False):
        copy = second_photo(load(product, path), generator)
        control.append(likeness(fine[path], texture(copy), places[path],
                                lay_over(found[path], details(copy, None, sift, contrast), matcher)))
    return {"images": compared["images"], "pairs": sorted(pairs, key=lambda p: (-p[0], p[1], p[2])), "second_photos": control}


def draw(product, pairs, output):
    """Each pair side by side, with the second photo turned like the first."""
    sift = cv2.SIFT_create(nfeatures=KEYPOINTS, contrastThreshold=0.01, edgeThreshold=20)
    contrast, matcher, side, text = cv2.createCLAHE(3, (8, 8)), cv2.BFMatcher(), 420, 22
    sheet = Image.new("RGB", (4 * side, max(1, -(-len(pairs) // 2)) * (side + text)), "white")
    pen = ImageDraw.Draw(sheet)
    for index, (value, a, b, score) in enumerate(pairs):
        first, second = load(product, a), load(product, b)
        transform = lay_over(details(first, None, sift, contrast), details(second, None, sift, contrast), matcher)
        if transform is not None:
            second = cv2.warpAffine(second, transform, (SIZE, SIZE))
        x, y = index % 2 * 2 * side, index // 2 * (side + text)
        pen.text((x + 4, y + 5), f"{index + 1}. {a} and {b}: texture {value:.2f}, {score} details", fill="black")
        for offset, picture in enumerate((first, second)):
            sheet.paste(Image.fromarray(picture).resize((side - 6, side - 6), Image.Resampling.LANCZOS), (x + offset * side, y + text))
    sheet.save(output, quality=90)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("product", choices=PRODUCTS)
    parser.add_argument("--same", type=float, help="texture agreement from which two photos show the same part")
    parser.add_argument("--same-flips", type=float, help="another limit for flipped nuts, whose photos are blurred")
    args = parser.parse_args()
    product = PRODUCTS[args.product]
    source, cache = product.results / "pair_scores.json", product.results / "pair_texture.json"
    if not source.exists():
        sys.exit("Run `prepare.py repeats` first.")
    compared = json.loads(source.read_text())
    measured = json.loads(cache.read_text()) if cache.exists() else None
    if not measured or measured["images"] != compared["images"]:
        measured = measure(product, compared)
        cache.write_text(json.dumps(measured) + "\n")
    pairs, control = measured["pairs"], measured["second_photos"]

    print("\nTexture agreement   candidate pairs   with 100+ details   artificial second photos")
    for low, high in zip(STEPS, STEPS[1:]):
        some = [p for p in pairs if low <= p[0] < high or (high == STEPS[-1] and p[0] >= high)]
        print(f"    {low:.2f} to {high:.2f}{len(some):>18}{sum(p[3] >= 100 for p in some):>19}"
              f"{sum(low <= c < high or (high == STEPS[-1] and c >= high) for c in control):>27}")
    print("\nThe 60 most similar pairs (texture, details):")
    for value, a, b, score in pairs[:60]:
        print(f"    {value:.3f}{score:>5}  {a}  {b}")

    if args.same is not None:
        flips = args.same if args.same_flips is None else args.same_flips
        same = [[value, a, b] for value, a, b, _ in pairs if value >= (flips if "/flip/" in a + b else args.same)]
        groups = [sorted(g) for g in make_groups(list(compared["images"]), [(a, b) for _, a, b in same]).values() if len(g) > 1]
        (product.results / "repeats.json").write_text(json.dumps(
            {"same_part": f"texture agreement of at least {args.same} ({flips} for flipped nuts)", "pairs": same, "groups": groups}, indent=1) + "\n")
        print(f"\nSame part at {args.same} or more: {len(same)} pairs, {len(groups)} parts, {sum(map(len, groups))} photos")
        print("Group sizes (photos: parts): " + (", ".join(
            f"{s}: {n}" for s, n in sorted(Counter(map(len, groups)).items())) or "none"))
        print("Parts with test photos:")
        print("\n".join(f"    {', '.join(g)}" for g in groups if any(p.startswith("test/") for p in g)) or "    none")
        print("Saved for the split step.")
    draw(product, pairs[:12], product.results / "texture_highest.jpg")
    limit = args.same if args.same is not None else pairs[min(len(pairs) - 1, 29)][0]
    near = sorted(pairs, key=lambda p: abs(p[0] - limit))[:12]
    draw(product, sorted(near, key=lambda p: -p[0]), product.results / "texture_borderline.jpg")
    print(f"Look at texture_highest.jpg and texture_borderline.jpg in {product.results}\n\nReview FINISHED. Nothing was trained.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
