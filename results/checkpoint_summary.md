# Hardware checkpoint result

**PASSED**

## Stage: synthetic

Started 2026-12-25 12:54:29 IST on MPS. macos 15.7.7, machine arm64, python 3.12.16, torch 2.8.0, torchvision 0.23.0, numpy 2.2.6, total_memory_gb 16.0

| Check | Result | Detail |
|---|---|---|
| Every operation runs on the device | Pass | forward and backward passes, CPU fallback off |
| Calculations match the CPU | Pass | probability difference 0.000000, gradient similarity 0.99997, least similar layer 0.99992 |
| The optimiser updates every layer | Pass | 158 of 158 weight tensors changed |
| Loss falls during training | Pass | 0.460 to 0.031 over 160 steps (must at least halve) |
| Model recognises unseen synthetic images | Pass | 100% of 64 images (guessing gives 50%, luck is ruled out from 66%) |
| Save and reload in a new CPU process | Pass | models/synthetic_checkpoint.pt, 37.6 ms per image on the CPU |
| CPU and training-device predictions agree | Pass | largest probability difference 0.000001 (must be under 0.01) |
| Grad-CAM heatmap | Pass | saved to results/synthetic_gradcam.png |
| Continuous training stays stable | Pass | 10 minutes, speed changed by -2.8% from start to end |

| Batch | Images/s | GPU memory GB | Process memory GB | Lowest free GB | Swap change GB |
|---|---|---|---|---|---|
| 4 | 20.2 | 1.17 | 0.48 | 2.97 | 0.0 |
| 8 | 30.0 | 1.15 | 0.51 | 3.07 | 0.0 |
| 16 | 32.6 | 2.39 | 0.44 | 2.02 | 0.0 |

## Stage: real

Started 2026-12-25 13:18:18 IST on MPS. macos 15.7.7, machine arm64, python 3.12.16, torch 2.8.0, torchvision 0.23.0, numpy 2.2.6, total_memory_gb 16.0

| Check | Result | Detail |
|---|---|---|
| No leaf is in both groups | Pass | 0 shared |
| Loss falls on real photographs | Pass | 0.638 to 0.303 over 4 epochs (must at least halve) |
| Model recognises held-out photographs | Pass | 46 of 48 correct (luck is ruled out from 33) |
| Save and reload in a new CPU process | Pass | models/real_checkpoint.pt, 32.0 ms per image on the CPU |
| CPU and training-device predictions agree | Pass | largest probability difference 0.000001 (must be under 0.01) |
| Grad-CAM heatmap | Pass | saved to results/real_gradcam.png |

Batch 8: GPU memory peak 1.15 GB, lowest free memory 3.21 GB, swap change 0.0 GB.
