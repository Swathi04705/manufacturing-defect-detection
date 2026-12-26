# Anomaly detection on screw: PatchCore

Protocol A, the official MVTec AD protocol: only good training images were learned from, and the official test
folder was scored once.

## Decisions at the threshold

The decision memory holds patches of 256 good images. The threshold comes from 64 other good images,
with 4.6% false alarms expected.

| Measure | Result | 95% interval |
|---|---|---|
| Defects found (recall) | 47 of 119 = 39.5% | 31.2% to 48.5% |
| False alarms on good images | 1 of 41 = 2.4% | 0.4% to 12.6% |
| Precision | 0.979 | |
| F1 | 0.563 | |
| Accuracy | 0.544 (always answering 'defective': 0.744) | |

Rule set beforehand: 'works well' means at most 5 defects missed and 4 false alarms. 'Works partly' means the
interval for defects found lies fully above the one for false alarms.
**Result: works partly.**

## Benchmark measures

The benchmark memory holds patches of all 320 good training images, with the authors' resizing and cropping.

| Measure | This project | Published reference |
|---|---|---|
| Image AUROC | 0.9682 (0.9371 to 0.9918) | 0.964 |
| Pixel AUROC | 0.9826 | 0.992 |
| PRO, up to a 30% false positive rate | 0.9107 (134 defect regions) | 0.971 |

The published values (Roth et al., CVPR 2022, 1% memory) are a reference, not a directly equivalent result. The
code, the random selection and the way regions are measured differ.
Defective images whose defect lies outside the crop: none.

## By defect type

| Type | Found at the threshold | Image AUROC | Pixel AUROC | PRO |
|---|---|---|---|---|
| manipulated front | 2 of 24 | 0.981 | 0.991 | 0.973 |
| scratch head | 6 of 24 | 0.980 | 0.996 | 0.989 |
| scratch neck | 22 of 25 | 0.998 | 0.999 | 0.995 |
| thread side | 3 of 23 | 0.891 | 0.929 | 0.713 |
| thread top | 14 of 23 | 0.988 | 0.998 | 0.992 |

Each type is compared with all good test images. The last three columns use the benchmark memory.

## Defects that were missed

- test/manipulated_front/000.png, score 2.667 (threshold 2.875)
- test/manipulated_front/001.png, score 2.724 (threshold 2.875)
- test/manipulated_front/002.png, score 2.522 (threshold 2.875)
- test/manipulated_front/003.png, score 2.447 (threshold 2.875)
- test/manipulated_front/004.png, score 2.67 (threshold 2.875)
- test/manipulated_front/005.png, score 2.606 (threshold 2.875)
- test/manipulated_front/006.png, score 2.865 (threshold 2.875)
- test/manipulated_front/008.png, score 2.691 (threshold 2.875)
- test/manipulated_front/009.png, score 2.869 (threshold 2.875)
- test/manipulated_front/010.png, score 2.702 (threshold 2.875)
- test/manipulated_front/011.png, score 2.281 (threshold 2.875)
- test/manipulated_front/012.png, score 2.321 (threshold 2.875)
- test/manipulated_front/013.png, score 2.303 (threshold 2.875)
- test/manipulated_front/014.png, score 2.582 (threshold 2.875)
- test/manipulated_front/015.png, score 2.792 (threshold 2.875)
- test/manipulated_front/016.png, score 2.342 (threshold 2.875)
- test/manipulated_front/017.png, score 2.293 (threshold 2.875)
- test/manipulated_front/018.png, score 2.364 (threshold 2.875)
- test/manipulated_front/019.png, score 2.293 (threshold 2.875)
- test/manipulated_front/020.png, score 2.277 (threshold 2.875)
- test/manipulated_front/021.png, score 2.274 (threshold 2.875)
- test/manipulated_front/023.png, score 2.242 (threshold 2.875)
- test/scratch_head/001.png, score 2.764 (threshold 2.875)
- test/scratch_head/002.png, score 2.374 (threshold 2.875)
- test/scratch_head/003.png, score 2.335 (threshold 2.875)
- test/scratch_head/004.png, score 2.065 (threshold 2.875)
- test/scratch_head/005.png, score 2.275 (threshold 2.875)
- test/scratch_head/006.png, score 2.363 (threshold 2.875)
- test/scratch_head/007.png, score 2.751 (threshold 2.875)
- test/scratch_head/008.png, score 2.03 (threshold 2.875)
- test/scratch_head/009.png, score 2.821 (threshold 2.875)
- test/scratch_head/012.png, score 2.725 (threshold 2.875)
- test/scratch_head/013.png, score 2.655 (threshold 2.875)
- test/scratch_head/014.png, score 2.138 (threshold 2.875)
- test/scratch_head/016.png, score 2.746 (threshold 2.875)
- test/scratch_head/017.png, score 2.641 (threshold 2.875)
- test/scratch_head/018.png, score 2.262 (threshold 2.875)
- test/scratch_head/021.png, score 2.619 (threshold 2.875)
- test/scratch_head/022.png, score 2.555 (threshold 2.875)
- test/scratch_head/023.png, score 2.848 (threshold 2.875)
- test/scratch_neck/005.png, score 2.24 (threshold 2.875)
- test/scratch_neck/006.png, score 2.519 (threshold 2.875)
- test/scratch_neck/011.png, score 2.174 (threshold 2.875)
- test/thread_side/000.png, score 2.514 (threshold 2.875)
- test/thread_side/001.png, score 2.438 (threshold 2.875)
- test/thread_side/002.png, score 2.822 (threshold 2.875)
- test/thread_side/003.png, score 2.323 (threshold 2.875)
- test/thread_side/004.png, score 2.359 (threshold 2.875)
- test/thread_side/005.png, score 2.798 (threshold 2.875)
- test/thread_side/006.png, score 2.314 (threshold 2.875)
- test/thread_side/008.png, score 2.336 (threshold 2.875)
- test/thread_side/009.png, score 2.061 (threshold 2.875)
- test/thread_side/010.png, score 2.311 (threshold 2.875)
- test/thread_side/011.png, score 2.576 (threshold 2.875)
- test/thread_side/012.png, score 2.059 (threshold 2.875)
- test/thread_side/013.png, score 2.296 (threshold 2.875)
- test/thread_side/015.png, score 2.18 (threshold 2.875)
- test/thread_side/016.png, score 2.204 (threshold 2.875)
- test/thread_side/018.png, score 2.545 (threshold 2.875)
- test/thread_side/019.png, score 2.341 (threshold 2.875)
- test/thread_side/020.png, score 2.095 (threshold 2.875)
- test/thread_side/021.png, score 2.161 (threshold 2.875)
- test/thread_side/022.png, score 2.405 (threshold 2.875)
- test/thread_top/002.png, score 2.764 (threshold 2.875)
- test/thread_top/003.png, score 2.621 (threshold 2.875)
- test/thread_top/008.png, score 2.574 (threshold 2.875)
- test/thread_top/009.png, score 2.418 (threshold 2.875)
- test/thread_top/013.png, score 2.59 (threshold 2.875)
- test/thread_top/014.png, score 2.788 (threshold 2.875)
- test/thread_top/017.png, score 2.119 (threshold 2.875)
- test/thread_top/018.png, score 2.85 (threshold 2.875)
- test/thread_top/022.png, score 2.58 (threshold 2.875)

## False alarms

- test/good/015.png, score 2.918 (threshold 2.875)

## Limits

- The threshold rests on only 64 images, so the true false alarm rate is uncertain.
- Only 41 good test images. One product and one camera setup.
