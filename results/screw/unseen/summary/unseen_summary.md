# Defect types that were never trained on: screw

This experiment was added after the PatchCore result on screw was known. Its rules were set before training.

Protocol B: supervised cross-validation on screw. Not the official MVTec AD protocol.
Split fingerprint: dad9863e1b535c5b

## Classifier with one type hidden

| Hidden type | Hidden-type defects found (95% interval) | False alarms on good images (95% interval) | Conclusion |
|---|---|---|---|
| manipulated_front | 5 of 24 = 20.8% (9.2% to 40.5%) | 1 of 41 = 2.4% (0.4% to 12.6%) | **not shown** |
| scratch_head | 10 of 24 = 41.7% (24.5% to 61.2%) | 1 of 41 = 2.4% (0.4% to 12.6%) | **works partly** |
| scratch_neck | 14 of 25 = 56.0% (37.1% to 73.3%) | 5 of 41 = 12.2% (5.3% to 25.5%) | **works partly** |
| thread_side | 10 of 23 = 43.5% (25.6% to 63.2%) | 3 of 41 = 7.3% (2.5% to 19.4%) | **works partly** |
| thread_top | 8 of 23 = 34.8% (18.8% to 55.1%) | 0 of 41 = 0.0% (0.0% to 8.6%) | **works partly** |

Rule set beforehand: 'works well' means at most 1 missed and 2 false alarms. 'Works partly' means the interval
for defects found lies fully above the one for false alarms.

## Next to PatchCore, on the same photos

| Hidden type | PatchCore, good screws only | Classifier, type hidden | p, Holm-corrected | PatchCore helps |
|---|---|---|---|---|
| manipulated_front | 2 of 24 | 5 of 24 | 0.4531 | not shown |
| scratch_head | 6 of 24 | 10 of 24 | 0.4375 | not shown |
| scratch_neck | 22 of 25 | 14 of 25 | 0.0391 | yes |
| thread_side | 3 of 23 | 10 of 23 | 0.1562 | not shown |
| thread_top | 14 of 23 | 8 of 23 | 0.3281 | not shown |

PatchCore raised 1 false alarms on the 41 good images. Rule set beforehand: it helps with a type if it finds
significantly more of the same photos (exact McNemar test, corrected p below 0.05) with at most 2 false alarms.
The two methods learn from different images, so this is not a general ranking.

## Baselines

| Hidden type | Same photos, five-fold models that saw the type | New models on the types they did see |
|---|---|---|
| manipulated_front | 7 of 24 | 69 of 95 |
| scratch_head | 20 of 24 | 62 of 95 |
| scratch_neck | 22 of 25 | 49 of 94 |
| thread_side | 11 of 23 | 66 of 96 |
| thread_top | 16 of 23 | 56 of 96 |

## Other measures

| Hidden type | Found at threshold 0.5 | False alarms at 0.5 | Mean ROC-AUC, hidden type against good |
|---|---|---|---|
| manipulated_front | 7 of 24 | 4 of 41 | 0.677 |
| scratch_head | 15 of 24 | 7 of 41 | 0.810 |
| scratch_neck | 21 of 25 | 7 of 41 | 0.901 |
| thread_side | 12 of 23 | 5 of 41 | 0.840 |
| thread_top | 16 of 23 | 4 of 41 | 0.844 |

## Hidden-type defects that were missed

- test/manipulated_front/004.png (round 1), probability of a defect 0.511
- test/manipulated_front/006.png (round 1), probability of a defect 0.252
- test/manipulated_front/013.png (round 1), probability of a defect 0.238
- test/manipulated_front/021.png (round 1), probability of a defect 0.054
- test/manipulated_front/000.png (round 2), probability of a defect 0.066
- test/manipulated_front/014.png (round 2), probability of a defect 0.003
- test/manipulated_front/015.png (round 2), probability of a defect 0.873
- test/manipulated_front/020.png (round 2), probability of a defect 0.011
- test/manipulated_front/001.png (round 3), probability of a defect 0.220
- test/manipulated_front/005.png (round 3), probability of a defect 0.407
- test/manipulated_front/009.png (round 3), probability of a defect 0.372
- test/manipulated_front/011.png (round 3), probability of a defect 0.293
- test/manipulated_front/007.png (round 4), probability of a defect 0.130
- test/manipulated_front/012.png (round 4), probability of a defect 0.182
- test/manipulated_front/017.png (round 4), probability of a defect 0.033
- test/manipulated_front/022.png (round 4), probability of a defect 0.042
- test/manipulated_front/002.png (round 5), probability of a defect 0.018
- test/manipulated_front/018.png (round 5), probability of a defect 0.061
- test/manipulated_front/019.png (round 5), probability of a defect 0.083
- test/scratch_head/006.png (round 1), probability of a defect 0.606
- test/scratch_head/009.png (round 1), probability of a defect 0.190
- test/scratch_head/013.png (round 1), probability of a defect 0.332
- test/scratch_head/003.png (round 2), probability of a defect 0.147
- test/scratch_head/014.png (round 2), probability of a defect 0.208
- test/scratch_head/017.png (round 2), probability of a defect 0.123
- test/scratch_head/016.png (round 3), probability of a defect 0.506
- test/scratch_head/005.png (round 4), probability of a defect 0.375
- test/scratch_head/011.png (round 4), probability of a defect 0.814
- test/scratch_head/023.png (round 4), probability of a defect 0.741
- test/scratch_head/001.png (round 5), probability of a defect 0.493
- test/scratch_head/004.png (round 5), probability of a defect 0.348
- test/scratch_head/021.png (round 5), probability of a defect 0.542
- test/scratch_head/022.png (round 5), probability of a defect 0.018
- test/scratch_neck/011.png (round 1), probability of a defect 0.508
- test/scratch_neck/014.png (round 1), probability of a defect 0.452
- test/scratch_neck/021.png (round 1), probability of a defect 0.470
- test/scratch_neck/023.png (round 2), probability of a defect 0.415
- test/scratch_neck/016.png (round 3), probability of a defect 0.526
- test/scratch_neck/018.png (round 3), probability of a defect 0.776
- test/scratch_neck/005.png (round 4), probability of a defect 0.559
- test/scratch_neck/006.png (round 4), probability of a defect 0.776
- test/scratch_neck/008.png (round 4), probability of a defect 0.646
- test/scratch_neck/003.png (round 5), probability of a defect 0.615
- test/scratch_neck/022.png (round 5), probability of a defect 0.486
- test/thread_side/001.png (round 1), probability of a defect 0.263
- test/thread_side/003.png (round 1), probability of a defect 0.407
- test/thread_side/016.png (round 1), probability of a defect 0.095
- test/thread_side/018.png (round 1), probability of a defect 0.132
- test/thread_side/011.png (round 2), probability of a defect 0.386
- test/thread_side/008.png (round 3), probability of a defect 0.204
- test/thread_side/017.png (round 3), probability of a defect 0.289
- test/thread_side/019.png (round 3), probability of a defect 0.342
- test/thread_side/000.png (round 4), probability of a defect 0.278
- test/thread_side/004.png (round 4), probability of a defect 0.506
- test/thread_side/021.png (round 4), probability of a defect 0.762
- test/thread_side/010.png (round 5), probability of a defect 0.395
- test/thread_side/012.png (round 5), probability of a defect 0.020
- test/thread_top/005.png (round 1), probability of a defect 0.203
- test/thread_top/012.png (round 1), probability of a defect 0.634
- test/thread_top/018.png (round 1), probability of a defect 0.909
- test/thread_top/020.png (round 1), probability of a defect 0.307
- test/thread_top/011.png (round 2), probability of a defect 0.177
- test/thread_top/014.png (round 2), probability of a defect 0.453
- test/thread_top/016.png (round 2), probability of a defect 0.680
- test/thread_top/022.png (round 2), probability of a defect 0.608
- test/thread_top/003.png (round 3), probability of a defect 0.289
- test/thread_top/004.png (round 3), probability of a defect 0.636
- test/thread_top/017.png (round 3), probability of a defect 0.662
- test/thread_top/006.png (round 4), probability of a defect 0.649
- test/thread_top/008.png (round 4), probability of a defect 0.719
- test/thread_top/009.png (round 4), probability of a defect 0.348
- test/thread_top/015.png (round 4), probability of a defect 0.104

## False alarms of the classifier

- test/good/018.png (manipulated_front hidden, round 1), probability of a defect 0.698
- test/good/030.png (scratch_head hidden, round 2), probability of a defect 0.761
- test/good/018.png (scratch_neck hidden, round 1), probability of a defect 0.531
- test/good/030.png (scratch_neck hidden, round 2), probability of a defect 0.555
- test/good/000.png (scratch_neck hidden, round 5), probability of a defect 0.667
- test/good/016.png (scratch_neck hidden, round 5), probability of a defect 0.721
- test/good/040.png (scratch_neck hidden, round 5), probability of a defect 0.668
- test/good/010.png (thread_side hidden, round 2), probability of a defect 0.787
- test/good/030.png (thread_side hidden, round 2), probability of a defect 0.967
- test/good/000.png (thread_side hidden, round 5), probability of a defect 0.962

## Limits

- The five rows share the same good images, so they are not independent. Do not add them together.
- PatchCore uses a larger network, so a difference cannot be credited to the method alone.
- Only 41 good test images. One product and one camera setup.

## Hidden types of which the classifier found more than PatchCore

Rule set beforehand: it finds significantly more of the same photos (exact McNemar test, p below 0.05) with at most 2 false alarms.
The p-values are Holm-corrected.
**Result: not shown for any type.**
