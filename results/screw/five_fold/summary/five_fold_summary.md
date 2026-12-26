# Five-fold classifier on screw: MobileNetV2

This experiment was added after the PatchCore result on screw was known. Its rules were set before training.

Protocol B: supervised cross-validation on screw. Not the official MVTec AD protocol.
Split fingerprint: dad9863e1b535c5b

## All 160 test images together (main result)

| Measure | Result (95% interval) |
|---|---|
| Defects found (recall) | 76 of 119 = 63.9% (54.9% to 71.9%) |
| False alarms on good images | 1 of 41 = 2.4% (0.4% to 12.6%) |
| Precision | 0.987 |
| F1 | 0.776 |
| Accuracy | 0.725 (always answering 'defective': 0.744) |

Rule set beforehand: 'works well' means at most 5 defects missed and 2 false alarms. 'Works partly' means the
interval for defects found lies fully above the one for false alarms.
**Result: works partly.**

## Each round

| Round | Accuracy | Precision | Recall | F1 | ROC-AUC | Defects missed | False alarms |
|---|---|---|---|---|---|---|---|
| 1 | 0.848 | 1.000 | 0.792 | 0.884 | 0.991 | 5 of 24 | 0 of 9 |
| 2 | 0.562 | 0.917 | 0.458 | 0.611 | 0.849 | 13 of 24 | 1 of 8 |
| 3 | 0.812 | 1.000 | 0.750 | 0.857 | 0.948 | 6 of 24 | 0 of 8 |
| 4 | 0.688 | 1.000 | 0.583 | 0.737 | 0.938 | 10 of 24 | 0 of 8 |
| 5 | 0.710 | 1.000 | 0.609 | 0.757 | 0.886 | 9 of 23 | 0 of 8 |
| Mean ± SD | 0.724 ± 0.113 | 0.983 ± 0.037 | 0.638 ± 0.134 | 0.769 ± 0.108 | 0.922 ± 0.055 | | |

A round has only 8 or 9 good test images, so its false alarm rate says little by itself.

## Defects found by type

| Type | Found |
|---|---|
| manipulated_front | 7 of 24 |
| scratch_head | 20 of 24 |
| scratch_neck | 22 of 25 |
| thread_side | 11 of 23 |
| thread_top | 16 of 23 |

## Wrong predictions

- Round 1: test/manipulated_front/004.png, probability of a defect 0.208
- Round 1: test/manipulated_front/013.png, probability of a defect 0.616
- Round 1: test/manipulated_front/021.png, probability of a defect 0.565
- Round 1: test/scratch_neck/011.png, probability of a defect 0.502
- Round 1: test/thread_top/020.png, probability of a defect 0.462
- Round 2: test/good/030.png, probability of a defect 0.530
- Round 2: test/manipulated_front/000.png, probability of a defect 0.482
- Round 2: test/manipulated_front/003.png, probability of a defect 0.496
- Round 2: test/manipulated_front/014.png, probability of a defect 0.510
- Round 2: test/manipulated_front/015.png, probability of a defect 0.492
- Round 2: test/manipulated_front/020.png, probability of a defect 0.484
- Round 2: test/scratch_head/014.png, probability of a defect 0.502
- Round 2: test/thread_side/007.png, probability of a defect 0.503
- Round 2: test/thread_side/011.png, probability of a defect 0.425
- Round 2: test/thread_side/015.png, probability of a defect 0.440
- Round 2: test/thread_side/022.png, probability of a defect 0.508
- Round 2: test/thread_top/011.png, probability of a defect 0.448
- Round 2: test/thread_top/014.png, probability of a defect 0.520
- Round 2: test/thread_top/016.png, probability of a defect 0.483
- Round 3: test/manipulated_front/005.png, probability of a defect 0.584
- Round 3: test/manipulated_front/011.png, probability of a defect 0.313
- Round 3: test/thread_side/008.png, probability of a defect 0.352
- Round 3: test/thread_side/017.png, probability of a defect 0.488
- Round 3: test/thread_side/019.png, probability of a defect 0.455
- Round 3: test/thread_top/003.png, probability of a defect 0.099
- Round 4: test/manipulated_front/012.png, probability of a defect 0.152
- Round 4: test/manipulated_front/017.png, probability of a defect 0.126
- Round 4: test/manipulated_front/022.png, probability of a defect 0.509
- Round 4: test/scratch_head/005.png, probability of a defect 0.179
- Round 4: test/scratch_neck/005.png, probability of a defect 0.690
- Round 4: test/thread_side/000.png, probability of a defect 0.285
- Round 4: test/thread_side/020.png, probability of a defect 0.598
- Round 4: test/thread_side/021.png, probability of a defect 0.651
- Round 4: test/thread_top/006.png, probability of a defect 0.177
- Round 4: test/thread_top/009.png, probability of a defect 0.429
- Round 5: test/manipulated_front/002.png, probability of a defect 0.395
- Round 5: test/manipulated_front/008.png, probability of a defect 0.351
- Round 5: test/manipulated_front/018.png, probability of a defect 0.263
- Round 5: test/manipulated_front/019.png, probability of a defect 0.005
- Round 5: test/scratch_head/021.png, probability of a defect 0.322
- Round 5: test/scratch_head/022.png, probability of a defect 0.003
- Round 5: test/scratch_neck/022.png, probability of a defect 0.326
- Round 5: test/thread_side/010.png, probability of a defect 0.493
- Round 5: test/thread_side/012.png, probability of a defect 0.001

The five models share most of their training images, so the intervals and the spread are approximate.

## Next to PatchCore, on the same photos

| | Defects found | False alarms |
|---|---|---|
| PatchCore, good screws only | 47 of 119 | 1 of 41 |
| Classifier, all types learned | 76 of 119 | 1 of 41 |

p = 1.5e-05. Rule set beforehand: the classifier helps if it finds significantly more of the same photos (exact McNemar test, p below 0.05) with at most 2 false alarms.
**Result: it helps.**
The classifier learned from these defect types and PatchCore did not, so this is not a general ranking.
