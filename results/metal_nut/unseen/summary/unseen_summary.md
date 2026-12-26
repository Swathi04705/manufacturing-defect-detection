# Defect types that were never trained on: metal nut

Protocol B: supervised cross-validation on metal nut. Not the official MVTec AD protocol.
Split fingerprint: 086d3cd46448f869

## Classifier with one type hidden

| Hidden type | Hidden-type defects found (95% interval) | False alarms on good images (95% interval) | Conclusion |
|---|---|---|---|
| bent | 15 of 25 = 60.0% (40.7% to 76.6%) | 0 of 22 = 0.0% (0.0% to 14.9%) | **works partly** |
| color | 11 of 22 = 50.0% (30.7% to 69.3%) | 0 of 22 = 0.0% (0.0% to 14.9%) | **works partly** |
| flip | 23 of 23 = 100.0% (85.7% to 100.0%) | 0 of 22 = 0.0% (0.0% to 14.9%) | **works well** |
| scratch | 17 of 23 = 73.9% (53.5% to 87.5%) | 1 of 22 = 4.5% (0.8% to 21.8%) | **works partly** |

Rule set beforehand: 'works well' means at most 1 missed and 1 false alarm. 'Works partly' means the interval
for defects found lies fully above the one for false alarms.

## Next to PatchCore, on the same photos

| Hidden type | PatchCore, good nuts only | Classifier, type hidden | p, Holm-corrected | PatchCore helps |
|---|---|---|---|---|
| bent | 25 of 25 | 15 of 25 | 0.0059 | yes |
| color | 22 of 22 | 11 of 22 | 0.0039 | yes |
| flip | 23 of 23 | 23 of 23 | 1.0000 | not shown |
| scratch | 22 of 23 | 17 of 23 | 0.1250 | not shown |

PatchCore raised 1 false alarms on the 22 good images. Rule set beforehand: it helps with a type if it finds
significantly more of the same photos (exact McNemar test, corrected p below 0.05) with at most 2 false alarms.
The two methods learn from different images, so this is not a general ranking.

## Baselines

| Hidden type | Same photos, five-fold models that saw the type | New models on the types they did see |
|---|---|---|
| bent | 23 of 25 | 59 of 68 |
| color | 16 of 22 | 64 of 71 |
| flip | 23 of 23 | 63 of 70 |
| scratch | 22 of 23 | 64 of 70 |

## Other measures

| Hidden type | Found at threshold 0.5 | False alarms at 0.5 | Mean ROC-AUC, hidden type against good |
|---|---|---|---|
| bent | 15 of 25 | 0 of 22 | 0.974 |
| color | 12 of 22 | 0 of 22 | 0.893 |
| flip | 23 of 23 | 0 of 22 | 1.000 |
| scratch | 17 of 23 | 1 of 22 | 0.896 |

## Hidden-type defects that were missed

- test/bent/004.png (round 1), probability of a defect 0.016
- test/bent/002.png (round 2), probability of a defect 0.020
- test/bent/005.png (round 2), probability of a defect 0.147
- test/bent/006.png (round 2), probability of a defect 0.028
- test/bent/016.png (round 2), probability of a defect 0.026
- test/bent/007.png (round 3), probability of a defect 0.113
- test/bent/014.png (round 3), probability of a defect 0.102
- test/bent/001.png (round 4), probability of a defect 0.124
- test/bent/024.png (round 4), probability of a defect 0.316
- test/bent/019.png (round 5), probability of a defect 0.202
- test/color/006.png (round 1), probability of a defect 0.380
- test/color/015.png (round 2), probability of a defect 0.007
- test/color/020.png (round 2), probability of a defect 0.010
- test/color/004.png (round 3), probability of a defect 0.150
- test/color/013.png (round 3), probability of a defect 0.267
- test/color/000.png (round 4), probability of a defect 0.070
- test/color/002.png (round 4), probability of a defect 0.001
- test/color/005.png (round 4), probability of a defect 0.014
- test/color/003.png (round 5), probability of a defect 0.532
- test/color/012.png (round 5), probability of a defect 0.062
- test/color/018.png (round 5), probability of a defect 0.003
- test/scratch/020.png (round 1), probability of a defect 0.078
- test/scratch/014.png (round 3), probability of a defect 0.454
- test/scratch/000.png (round 4), probability of a defect 0.068
- test/scratch/022.png (round 4), probability of a defect 0.037
- test/scratch/001.png (round 5), probability of a defect 0.837
- test/scratch/009.png (round 5), probability of a defect 0.309

## False alarms of the classifier

- test/good/011.png (scratch hidden, round 4), probability of a defect 0.610

## Limits

- The four rows share the same good images, so they are not independent. Do not add them together.
- PatchCore uses a larger network, so a difference cannot be credited to the method alone.
- Only 22 good test images. One product and one camera setup.
