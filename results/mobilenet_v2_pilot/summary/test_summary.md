# Test result of all 5 rounds: mobilenet_v2_pilot

Protocol B: supervised cross-validation. Not comparable with published MVTec AD benchmark results.
Split fingerprint: 687eb6f36342ad13

## All 110 test images together (main result)

| Measure | Result | 95% interval |
|---|---|---|
| Defects found (recall) | 70 of 70 = 1.000 | 0.948 to 1.000 |
| False alarms on good images | 0 of 40 = 0.000 | 0.000 to 0.088 |
| Precision | 1.000 | |
| F1 | 1.000 | |
| Accuracy | 1.000 (always guessing the larger class: 0.636) | |

## Each round

| Round | Accuracy | Precision | Recall | F1 | ROC-AUC | Defects missed | False alarms |
|---|---|---|---|---|---|---|---|
| 1 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 0 of 14 | 0 of 8 |
| 2 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 0 of 14 | 0 of 8 |
| 3 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 0 of 14 | 0 of 8 |
| 4 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 0 of 14 | 0 of 8 |
| 5 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 0 of 14 | 0 of 8 |
| Mean ± SD | 1.000 ± 0.000 | 1.000 ± 0.000 | 1.000 ± 0.000 | 1.000 ± 0.000 | 1.000 ± 0.000 | | |

## Defects found by type

| Type | Found |
|---|---|
| crack | 18 of 18 |
| cut | 17 of 17 |
| hole | 18 of 18 |
| print | 17 of 17 |

## Wrong predictions

None

The intervals treat images as independent. The five models share most of their training images,
so the intervals and the spread between rounds are approximate.
