# MobileNetV2 training pipeline (one-fold pilot)

This is protocol B in `evaluation_protocol.md`: our own supervised cross-validation. It is not the
official MVTec AD benchmark, and its results must not be compared with published benchmark scores.

## Data flow

1. `dataset.py` checks that the split file still has fingerprint `687eb6f36342ad13`, then reads it.
   It reuses `role()` and `verify()` from `data_prep/hazelnut.py`, so there is one definition of what
   each image is used for. Nothing writes to `splits/` or `data/`.
2. Each image is checked against its saved checksum, resized to 224 x 224 and normalised with the
   ImageNet mean and standard deviation. The whole picture is kept, because a defect can be near the edge.
3. Training images also get random flips, rotation and small light changes. Validation and test images never do.
4. `train.py` trains on the training part. After every epoch it measures the validation part.
5. The epoch with the lowest validation loss is kept. The decision threshold is then chosen on validation (best F1).
6. `evaluate.py` is a separate step that opens the test fold, once per run.

## Transfer learning

MobileNetV2 has 19 feature blocks (0 to 18) and a classification layer. It starts from ImageNet
weights, and the 1,000-class layer is replaced by one output: the probability of a defect.

| | Phase 1 | Phase 2 |
|---|---|---|
| Learns | Classification layer only (1,281 weights) | Classification layer and blocks 14 to 18 (1,682,625 weights) |
| Stays frozen | Blocks 0 to 18 | Blocks 0 to 13 |
| Learning rate | 0.001 | 0.0001 |
| Epochs | 5 | Up to 25, with early stopping after 7 without improvement |

- The new layer starts with random weights. Training it alone first stops it from damaging the pretrained ones.
- Early blocks detect general edges and textures, so they stay fixed. Only 42 defective images are available
  for training, which is too few to retrain the whole network safely.
- Batch normalisation keeps its ImageNet statistics, because a batch of 8 holds about one defective image.

## Class imbalance

There are about 8 good training images for each defective one. The loss gives defective images about 8 times the
weight, calculated from the training part only. Accuracy alone is misleading: calling every validation
image good already gives 86%. Read recall, precision and F1 first.

## Memory

The defaults use batch 8, which peaked at 1.15 GB of GPU memory in the hardware checkpoint. The script
prints the free memory before training and records the peak afterwards. If memory runs out, it stops with
advice. It never changes the batch size by itself, because that would change the experiment.

## Results of a run

Each run gets a new folder, `results/mobilenet_v2_pilot/round1_<date>_<time>/`, so nothing is overwritten.

| File | Content |
|---|---|
| `config.toml` | Copy of the settings |
| `run.json` | Status, split fingerprint, versions, time, best epoch, threshold and memory |
| `history.csv`, `training_curves.png` | Loss and accuracy for every epoch |
| `best_model.pt` | Best model with its threshold, image size and split fingerprint |
| `validation_metrics.json` | Accuracy, precision, recall, F1, ROC-AUC, confusion matrix, defects found by type |
| `validation_predictions.csv` | The prediction for every validation image |
| `validation_confusion.png` | Confusion matrix |
| `test_*` | The same three files for the test fold, created only by `evaluate.py` |

## Rules for a defensible result

- **Settle the settings before testing.** Run `evaluate.py` only when no setting will change any more.
- **Limit tuning on round 1.** Its validation images are the test images of round 2. Choosing settings to suit
  them would make round 2 look better than it is. Use the pilot to find faults, not to chase a score. If
  settings are changed because of the pilot, say so in the report.
- **Validation scores are optimistic**, because the same images chose the epoch and the threshold.
- **One round is not a result.** It tests only 22 images. Report all five rounds with their variation.
- **Watch for a folder shortcut.** Most good images come from the official training folder and all defective ones
  come from the test folder. The metrics therefore list false alarms for each folder separately.
- **Repeatability.** Seeds are fixed. Repeated CPU runs gave identical histories. MPS runs may differ slightly.
