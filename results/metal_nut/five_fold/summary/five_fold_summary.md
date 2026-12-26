# Five-fold classifier on metal nut: MobileNetV2

Protocol B: supervised cross-validation on metal nut. Not the official MVTec AD protocol.
Split fingerprint: 086d3cd46448f869

## All 115 test images together (main result)

| Measure | Result (95% interval) |
|---|---|
| Defects found (recall) | 84 of 93 = 90.3% (82.6% to 94.8%) |
| False alarms on good images | 1 of 22 = 4.5% (0.8% to 21.8%) |
| Precision | 0.988 |
| F1 | 0.944 |
| Accuracy | 0.913 (always answering 'defective': 0.809) |

Rule set beforehand: 'works well' means at most 4 defects missed and 1 false alarm. 'Works partly' means the
interval for defects found lies fully above the one for false alarms.
**Result: works partly.**

## Each round

| Round | Accuracy | Precision | Recall | F1 | ROC-AUC | Defects missed | False alarms |
|---|---|---|---|---|---|---|---|
| 1 | 0.958 | 1.000 | 0.947 | 0.973 | 1.000 | 1 of 19 | 0 of 5 |
| 2 | 0.920 | 1.000 | 0.900 | 0.947 | 1.000 | 2 of 20 | 0 of 5 |
| 3 | 0.909 | 0.944 | 0.944 | 0.944 | 0.972 | 1 of 18 | 1 of 4 |
| 4 | 0.864 | 1.000 | 0.833 | 0.909 | 0.972 | 3 of 18 | 0 of 4 |
| 5 | 0.909 | 1.000 | 0.889 | 0.941 | 0.972 | 2 of 18 | 0 of 4 |
| Mean ± SD | 0.912 ± 0.034 | 0.989 ± 0.025 | 0.903 ± 0.047 | 0.943 ± 0.023 | 0.983 ± 0.015 | | |

A round has only 4 or 5 good test images, so its false alarm rate says little by itself.

## Defects found by type

| Type | Found |
|---|---|
| bent | 23 of 25 |
| color | 16 of 22 |
| flip | 23 of 23 |
| scratch | 22 of 23 |

## Wrong predictions

- Round 1: test/color/001.png, probability of a defect 0.142
- Round 2: test/bent/002.png, probability of a defect 0.385
- Round 2: test/bent/006.png, probability of a defect 0.019
- Round 3: test/color/004.png, probability of a defect 0.101
- Round 3: test/good/004.png, probability of a defect 0.251
- Round 4: test/color/000.png, probability of a defect 0.185
- Round 4: test/color/002.png, probability of a defect 0.639
- Round 4: test/scratch/000.png, probability of a defect 0.453
- Round 5: test/color/003.png, probability of a defect 0.487
- Round 5: test/color/018.png, probability of a defect 0.026

The five models share most of their training images, so the intervals and the spread are approximate.
