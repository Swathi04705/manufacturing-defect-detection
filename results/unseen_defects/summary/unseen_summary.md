# Finding defect types that were never trained on

Protocol B: supervised, one defect type hidden. Not the official MVTec AD protocol.
Split fingerprint: 687eb6f36342ad13. Separate from the finished five-fold experiment.

## Main result

| Hidden type | Hidden-type defects found (95% interval) | False alarms on good images (95% interval) | Conclusion |
|---|---|---|---|
| crack | 14 of 18 = 77.8% (54.8% to 91.0%) | 0 of 40 = 0.0% (0.0% to 8.8%) | **generalises partly** |
| cut | 17 of 17 = 100.0% (81.6% to 100.0%) | 0 of 40 = 0.0% (0.0% to 8.8%) | **generalises well** |
| hole | 17 of 18 = 94.4% (74.2% to 99.0%) | 0 of 40 = 0.0% (0.0% to 8.8%) | **generalises well** |
| print | 5 of 17 = 29.4% (13.3% to 53.1%) | 0 of 40 = 0.0% (0.0% to 8.8%) | **generalises partly** |

Rule set before training: 'generalises well' means at most 1 missed and at most 2 false alarms.
'Generalises partly' means the interval for defects found lies fully above the one for false alarms.

## Baselines

| Hidden type | Same images, finished models that saw the type | New models on the types they did see |
|---|---|---|
| crack | 18 of 18 | 52 of 52 |
| cut | 17 of 17 | 53 of 53 |
| hole | 18 of 18 | 52 of 52 |
| print | 17 of 17 | 50 of 53 |

Always answering 'defective' would find every hidden defect, with a false alarm on every good image.

## Other measures

| Hidden type | Found at threshold 0.5 | False alarms at 0.5 | Mean ROC-AUC, hidden type against good |
|---|---|---|---|
| crack | 14 of 18 | 0 of 40 | 1.000 |
| cut | 17 of 17 | 0 of 40 | 1.000 |
| hole | 17 of 18 | 0 of 40 | 1.000 |
| print | 6 of 17 | 1 of 40 | 0.832 |

## Hidden-type defects that were missed

- test/crack/010.png (round 3), probability of a defect 0.014
- test/crack/016.png (round 3), probability of a defect 0.020
- test/crack/017.png (round 3), probability of a defect 0.252
- test/crack/007.png (round 5), probability of a defect 0.269
- test/hole/016.png (round 3), probability of a defect 0.119
- test/print/003.png (round 1), probability of a defect 0.000
- test/print/005.png (round 1), probability of a defect 0.000
- test/print/011.png (round 1), probability of a defect 0.000
- test/print/016.png (round 1), probability of a defect 0.001
- test/print/001.png (round 2), probability of a defect 0.647
- test/print/009.png (round 2), probability of a defect 0.093
- test/print/004.png (round 3), probability of a defect 0.103
- test/print/007.png (round 3), probability of a defect 0.035
- test/print/015.png (round 4), probability of a defect 0.000
- test/print/006.png (round 5), probability of a defect 0.149
- test/print/013.png (round 5), probability of a defect 0.000
- test/print/014.png (round 5), probability of a defect 0.011

## False alarms

None

## Limits

- The four rows share the same good images, so they are not independent. Do not add them together.
- Cracks, cuts and holes all show broken shell. Print looks different, so it is the hardest test.
- The test images were already used in the five-fold experiment. The settings were locked before that test.
