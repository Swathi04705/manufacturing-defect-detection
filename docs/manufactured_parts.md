# Manufactured parts: metal nut and screw

These experiments repeat the hazelnut methods on real manufactured parts from MVTec AD. The rules below were fixed
before any image was downloaded. The hazelnut files are only imported, never changed.

## Experiments

| | Protocol | Learns from | Tested on |
|---|---|---|---|
| 1. PatchCore, metal nut and screw | A, official MVTec AD | good training images only | the official test folder, once |
| 2. Five-fold MobileNetV2, metal nut | B, supervised | good images and defects of other folds | every test image once, over 5 rounds |
| 3. Unseen defect types, metal nut | B, with one type hidden | as 2, without the hidden type | the same test folds |

Results of protocol A and protocol B are never mixed. Only protocol A is comparable in kind with published work, and
the published values are a reference, because code and random choices differ.

## PatchCore: two memories

- **Benchmark memory:** patches of all good training images, resized to 256 and cropped to 224 as in the authors' code.
  It gives AUROC and PRO, which need no threshold.
- **Decision memory:** patches of about 80% of the good training images, whole photo resized to 224.
- **Threshold:** the other 20% are calibration images. They never enter the decision memory. With n of them, the
  threshold is the score at position 0.95 x (n + 1), rounded up, so at most 5% false alarms are expected.
  A photo is called defective if its score is above the threshold.

## Metal nut: no mirroring

The defect 'flip' is a nut that lies upside down. Its hooks then lean the other way, so a mirrored good nut has the
outline of a flipped one. A rotation never changes the direction of the hooks. Training therefore uses quarter turns
(0, 90, 180, 270 degrees) and brightness and contrast changes of up to 10%, and no mirroring. The `check` step
measures the hook direction in every photo and stops if it contradicts this.

## Repeated parts

The `repeats` step compares surface details of all photos. Photos of one part stay in one fold, and never on both
sides of the memory and calibration images. The dataset has no part numbers, so this cannot be guaranteed. A flipped
photo cannot be linked to an upright photo of the same nut, because they show different sides.

## Rules set beforehand

| Experiment | 'Works well' means at most |
|---|---|
| PatchCore, metal nut | 4 of 93 defects missed and 2 of 22 false alarms |
| PatchCore, screw | 5 of 119 defects missed and 4 of 41 false alarms |
| Five-fold classifier | 4 of 93 defects missed and 1 of 22 false alarms |
| Each unseen type | 1 defect missed and 1 of 22 false alarms |

'Works partly' means that the 95% interval for defects found lies fully above the one for false alarms. Anything else
is 'not shown'. PatchCore helps with an unseen type if it finds significantly more of the same photos (exact McNemar
test, Holm-corrected over the four types, p below 0.05) with at most 2 of 22 false alarms.

Each test folder is scored once per model. Weak results are reported as they are.

## Commands

Run from the project folder after `source env.sh`. The same `prepare.py` and `patchcore.py` steps work with `screw`.

    .venv/bin/python parts/prepare.py structure metal_nut
    .venv/bin/python parts/prepare.py check metal_nut
    .venv/bin/python parts/prepare.py repeats metal_nut
    .venv/bin/python parts/prepare.py split metal_nut
    .venv/bin/python parts/patchcore.py check metal_nut
    .venv/bin/python parts/patchcore.py build metal_nut --approved FINGERPRINT
    .venv/bin/python parts/patchcore.py test metal_nut
    .venv/bin/python parts/patchcore.py summary metal_nut
    .venv/bin/python parts/classifier.py five_fold check      # then train, test, summary
    .venv/bin/python parts/classifier.py unseen check         # then train, test, summary
