# Manufacturing Defect Detection Using Deep Learning and Computer Vision

A machine learning project for detecting manufacturing defects using supervised image classification and unsupervised anomaly detection.

The project explores defect detection across three MVTec AD categories:

- **Hazelnut** — natural-product defect detection.
- **Metal Nut** — manufactured-component defect detection.
- **Screw** — manufactured-component defect detection.

Developed and evaluated on an Apple Silicon MacBook Air (M4, 16 GB RAM), using PyTorch and Apple's Metal Performance Shaders (MPS).

## Experiments and Results

| Experiment | Main result | Documentation |
|---|---|---|
| Hazelnut MobileNetV2, five-fold evaluation | 70/70 defects detected; 0/40 false alarms | `docs/training_pipeline.md` |
| Grad-CAM analysis | Strongest response touches the defect in 63/70 images | `docs/gradcam_analysis.md` |
| Unseen hazelnut defect types | Cut: 17/17; Hole: 17/18; Crack: 14/18; Print: 5/17 | `docs/unseen_defects.md` |
| Hazelnut PatchCore | 70/70 defects detected; 0/40 false alarms | `docs/anomaly_detection.md` |
| Metal Nut and Screw experiments | Supervised five-fold evaluation, unseen defect experiments and PatchCore comparisons | `docs/manufactured_parts.md` |

**Evaluation protocols matter:** Hazelnut PatchCore follows the official MVTec AD training and testing structure. The supervised experiments use separately designed project splits. Their results must not be presented as directly comparable to published MVTec benchmark results.

See `docs/evaluation_protocol.md` for the full methodology and limitations.

## Model Architecture and Workflow

The project explores two complementary approaches to manufacturing defect detection:

### 1. Supervised Image Classification

MobileNetV2 is used to classify product images into normal and defective categories. The model learns visual patterns from labelled training images and predicts whether an input product is defective.

Grad-CAM is used to visualise the image regions that influence the model's predictions, helping inspect whether its attention is focused on relevant defect areas.

### 2. Unsupervised Anomaly Detection

PatchCore is used to identify abnormal patterns without requiring defective examples during training. It learns representations of normal product images and compares test-image features against the learned normal feature memory.

Images with sufficiently high anomaly scores are identified as potential defects.

### 3. Evaluation Across Product Categories

Both approaches are explored across Hazelnut, Metal Nut and Screw categories from MVTec AD.

The experiments investigate classification performance, anomaly detection, visual explanations and the ability to identify defect types that were not explicitly represented during supervised training.

## Project Structure

| Folder | Purpose |
|---|---|
| `analysis/` | Grad-CAM and visualisation analysis |
| `checks/` | Environment checks and hardware experiments |
| `configs/` | Model configurations |
| `data_prep/` | Dataset preparation and duplicate-image checks |
| `demo/` | Streamlit applications and image inspectors |
| `docs/` | Methodology, evaluation and experiment documentation |
| `experiments/` | Hazelnut experiments and unseen-defect evaluation |
| `parts/` | Metal Nut and Screw preparation, classification and PatchCore |
| `results/` | Selected experiment summaries, metrics and visualisations |
| `splits/` | Approved dataset split and calibration records |
| `training/` | Dataset loading, model training and evaluation |

## Datasets

This project uses the MVTec Anomaly Detection (MVTec AD) dataset.

Download the dataset from the [official MVTec AD download page](https://www.mvtec.com/company/research/datasets/mvtec-ad/downloads).

The dataset is not included in this repository. After downloading and extracting it, place the relevant categories under:

```text
data/raw/
├── hazelnut/
├── metal_nut/
└── screw/
```

Preserve the original `train`, `test` and `ground_truth` directory structures.

The approved split files are included in `splits/`. Do not regenerate the approved splits when reproducing the reported experiments.

**Dataset licence:** MVTec AD is distributed under CC BY-NC-SA 4.0. Refer to the official dataset terms before using or redistributing the dataset or derived materials.

## Environment Setup

The original development environment uses:

- Apple Silicon Mac
- Python 3.12.16
- PyTorch 2.8.0
- torchvision 0.23.0
- MPS acceleration

The repository includes `pyproject.toml`, `uv.lock` and `env.sh`.

From the project directory:

```bash
source env.sh
uv python install 3.12.16
uv sync --locked
```

Check the environment:

```bash
.venv/bin/python checks/verify_environment.py
```

The included environment configuration is designed around the original Apple Silicon setup. Other operating systems and hardware configurations may require adjustments.

## Running the Applications

The project contains two Streamlit applications.

**Hazelnut application**

```bash
.venv/bin/streamlit run demo/app.py
```

**Manufactured-parts application**

```bash
.venv/bin/streamlit run demo/parts_app.py
```

Open the local Streamlit URL printed in the terminal, normally `http://localhost:8501`.

The trained model files are not included in this Git repository. The applications require their corresponding model artifacts to be available locally. A separate model distribution or download procedure must be provided before a fresh clone can run the trained-model demonstrations.

See `docs/demo.md` and `docs/manufactured_parts.md`.

## Reproducing Experiments

The repository includes approved split files, configurations, experiment scripts and selected final results.

The scripts contain safeguards against accidentally overwriting existing experiment results. Do not rerun split-generation, training or test-evaluation commands on the original project directory without first understanding those safeguards.

For detailed experiment procedures, consult:

- `docs/evaluation_protocol.md`
- `docs/hazelnut_data.md`
- `docs/training_pipeline.md`
- `docs/anomaly_detection.md`
- `docs/unseen_defects.md`
- `docs/manufactured_parts.md`

Random seeds are fixed where applicable, but results may vary across hardware and software environments.

## Repository Contents and Exclusions

To keep the repository lightweight:

- Dataset images are excluded.
- Trained model weights and large anomaly-map files are excluded.
- Detailed individual experiment runs are retained locally rather than uploaded.
- Selected summaries, evaluation metrics, approved splits and visualisations are included.

This repository therefore contains the project source and selected research evidence, not a complete downloadable copy of all experimental artifacts.

## Limitations

- Evaluation is limited to the selected MVTec AD categories.
- Results depend on the dataset, image resolution, split design and experimental settings.
- Grad-CAM provides visual explanations, not pixel-accurate defect segmentation.
- Unseen-defect performance varies considerably by defect type.
- Some experiments reuse images from the broader test collection; the documentation describes these limitations.
- A complete rebuild on a separate computer has not yet been independently verified.

## Acknowledgements

Thanks to the MVTec team for providing the MVTec Anomaly Detection dataset for research.

For dataset terms and attribution, see the [official MVTec AD page](https://www.mvtec.com/company/research/datasets/mvtec-ad).
