# Anomaly detection on metal nut: PatchCore

Protocol A, the official MVTec AD protocol: only good training images were learned from, and the official test
folder was scored once.

## Decisions at the threshold

The decision memory holds patches of 170 good images. The threshold comes from 44 other good images,
with 4.4% false alarms expected.

| Measure | Result | 95% interval |
|---|---|---|
| Defects found (recall) | 92 of 93 = 98.9% | 94.2% to 99.8% |
| False alarms on good images | 1 of 22 = 4.5% | 0.8% to 21.8% |
| Precision | 0.989 | |
| F1 | 0.989 | |
| Accuracy | 0.983 (always answering 'defective': 0.809) | |

Rule set beforehand: 'works well' means at most 4 defects missed and 2 false alarms. 'Works partly' means the
interval for defects found lies fully above the one for false alarms.
**Result: works well.**

## Benchmark measures

The benchmark memory holds patches of all 220 good training images, with the authors' resizing and cropping.

| Measure | This project | Published reference |
|---|---|---|
| Image AUROC | 0.9966 (0.9883 to 1.0000) | 0.997 |
| Pixel AUROC | 0.9826 | 0.984 |
| PRO, up to a 30% false positive rate | 0.9351 (131 defect regions) | 0.912 |

The published values (Roth et al., CVPR 2022, 1% memory) are a reference, not a directly equivalent result. The
code, the random selection and the way regions are measured differ.
Defective images whose defect lies outside the crop: none.

## By defect type

| Type | Found at the threshold | Image AUROC | Pixel AUROC | PRO |
|---|---|---|---|---|
| bent | 25 of 25 | 1.000 | 0.994 | 0.975 |
| color | 22 of 22 | 1.000 | 0.994 | 0.984 |
| flip | 23 of 23 | 1.000 | 0.981 | 0.940 |
| scratch | 22 of 23 | 0.986 | 0.972 | 0.928 |

Each type is compared with all good test images. The last three columns use the benchmark memory.

## Defects that were missed

- test/scratch/022.png, score 3.724 (threshold 3.876)

## False alarms

- test/good/007.png, score 4.258 (threshold 3.876)

## Limits

- The threshold rests on only 44 images, so the true false alarm rate is uncertain.
- Only 22 good test images. One product and one camera setup.
