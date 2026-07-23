# Concrete Crack Segmentation (U-Net++ & YOLOv8-Seg)

This repository is an extension of the [`MrMA-Nyathi/DL-Concrete-Crack-Detection`](https://github.com/MrMA-Nyathi/DL-Concrete-Crack-Detection) repository. It adds **U-Net++** and **YOLOv8-Seg** to the concrete crack segmentation stage.

> This extension does not replace the original pipeline. The Custom CNN, Custom U-Net, Custom FCN, crack-width calculation, and laser-calibration stages remain unchanged.

## Added features

- A standard U-Net++ architecture with nested skip connections.
- Standard YOLOv8-Seg, using `yolov8n-seg.pt` by default.
- COCO segmentation to YOLO polygon conversion without resplitting the dataset.
- Conversion of YOLO instance masks into one merged binary mask.
- Mask-threshold selection using the validation set only.
- Global pixel-level Accuracy, IoU, Precision, Recall, and F1 evaluation.
- Reproducible output containing checkpoints, configuration snapshots, environment information, training histories, thresholds, metrics, and predicted masks.
- Generation of Figures 1–8 and Tables 1–5 from the paper template.

## Safe integration

Reading `AGENTS.md` or `README.md` does not automatically modify or delete any files. All new implementation code is placed under `Segmentation/enhanced/`.

Do not delete, rename, or overwrite:

- `Classification/`
- `Measurement/`
- `Segmentation/train/`
- `Segmentation/valid/`
- `Segmentation/test/`
- `Segmentation/Custom U-Net.py`
- `Segmentation/Custom FCN.py`

Create a separate Git branch before integrating the extension:

```bash
cd DL-Concrete-Crack-Detection
git status
git switch -c add-unetpp-yolov8-seg
```

Do not allow a coding agent to use `git clean`, `git reset --hard`, `rm -rf`, or similar destructive commands in this repository.

## Expected project structure

```text
DL-Concrete-Crack-Detection/
├── Classification/                     # unchanged
├── Measurement/                        # unchanged
├── Segmentation/
│   ├── train/                          # unchanged
│   ├── valid/                          # unchanged
│   ├── test/                           # unchanged
│   ├── Custom U-Net.py                 # unchanged
│   ├── Custom FCN.py                   # unchanged
│   └── enhanced/
│       ├── config.yaml
│       ├── common.py
│       ├── unetpp.py
│       ├── train_unetpp.py
│       ├── prepare_yolo.py
│       ├── train_yolov8_seg.py
│       ├── generate_figures.py
│       ├── generate_tables.py
│       ├── run_experiments.py
│       └── tests/
├── AGENTS.md
├── README.md
├── requirements-extension.txt
└── outputs/                            # created at runtime
```

## Installation

Python **3.10 or 3.11** is recommended for TensorFlow compatibility.

Run the following commands from the repository root:

```bash
python -m venv .venv
```

### Windows PowerShell

```powershell
.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements-extension.txt
```

If PowerShell prevents virtual-environment activation:

```powershell
Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass
.venv\Scripts\Activate.ps1
```

### Linux or macOS

```bash
source .venv/bin/activate
python -m pip install --upgrade pip
pip install -r requirements-extension.txt
```

Update the following file if your dataset paths or compute settings differ:

```text
Segmentation/enhanced/config.yaml
```

## Dataset requirements

Each split must retain its existing COCO annotation file:

```text
Segmentation/train/_annotations.coco.json
Segmentation/valid/_annotations.coco.json
Segmentation/test/_annotations.coco.json
```

All four segmentation models must use exactly the same training, validation, and test splits. The test set must not be used for early stopping, threshold selection, or training-time model selection.

The default configuration is:

```yaml
splits:
  train: Segmentation/train
  valid: Segmentation/valid
  test: Segmentation/test

annotation_file: _annotations.coco.json
```

## Running the two added models

Run the complete added-model workflow:

```bash
python Segmentation/enhanced/run_experiments.py \
  --config Segmentation/enhanced/config.yaml
```

This command:

1. Generates the static figures.
2. Generates the static reference tables.
3. Trains U-Net++.
4. Converts the COCO labels to YOLO segmentation format.
5. Trains and evaluates YOLOv8-Seg.

Alternatively, run each stage separately.

### Generate static figures

```bash
python Segmentation/enhanced/generate_figures.py \
  --config Segmentation/enhanced/config.yaml \
  --static
```

### Generate static tables

```bash
python Segmentation/enhanced/generate_tables.py \
  --config Segmentation/enhanced/config.yaml \
  --static
```

### Train U-Net++

```bash
python Segmentation/enhanced/train_unetpp.py \
  --config Segmentation/enhanced/config.yaml
```

U-Net++ outputs are written to:

```text
outputs/unetpp/
├── best.keras
├── history.csv
├── metrics.json
├── threshold.json
├── environment.json
├── config.snapshot.yaml
└── predictions/
```

### Prepare the YOLO segmentation dataset

```bash
python Segmentation/enhanced/prepare_yolo.py \
  --config Segmentation/enhanced/config.yaml
```

The converted dataset is written to:

```text
outputs/yolo_dataset/
├── dataset.yaml
├── images/
└── labels/
```

This conversion changes only the annotation format. It does not create a new split or move images between splits.

### Train YOLOv8-Seg

```bash
python Segmentation/enhanced/train_yolov8_seg.py \
  --config Segmentation/enhanced/config.yaml
```

Ultralytics may download `yolov8n-seg.pt` during the first run, so an internet connection may be required.

YOLOv8-Seg outputs are written to:

```text
outputs/yolov8_seg/
├── train/
├── history.csv
├── metrics.json
├── threshold.json
├── environment.json
├── config.snapshot.yaml
└── predictions/
```

## Quick smoke test

Before a full training run, temporarily change the following values in `config.yaml`:

```yaml
epochs: 2
patience: 2

yolo:
  epochs: 2
  patience: 2
```

After confirming that the pipeline runs correctly, restore the intended experimental settings, for example:

```yaml
epochs: 150
patience: 30

yolo:
  epochs: 150
  patience: 30
```

Do not use smoke-test results in the paper.

## Baseline result contract

Figures 6–8 and Table 4 require standardized outputs from the two unchanged baseline models:

```text
outputs/custom_unet/
├── history.csv
├── metrics.json
└── predictions/<image-stem>.png

outputs/custom_fcn/
├── history.csv
├── metrics.json
└── predictions/<image-stem>.png
```

The two added models automatically write compatible outputs to:

```text
outputs/unetpp/
outputs/yolov8_seg/
```

Each `metrics.json` file must contain real test-set results with the following keys:

```json
{
  "model": "Model name",
  "accuracy": 0.0,
  "iou": 0.0,
  "precision": 0.0,
  "recall": 0.0,
  "f1": 0.0
}
```

Do not copy published metrics into reproduced-result files.

## Generating figures

After outputs for all four models are available, run:

```bash
python Segmentation/enhanced/generate_figures.py \
  --config Segmentation/enhanced/config.yaml \
  --results
```

Figures are written to `outputs/figures/`:

1. `figure_1_pipeline.png` — overall methodology.
2. `figure_2_dataset_examples.png` — dataset examples.
3. `figure_3_custom_cnn.png` — reproduced Custom CNN architecture.
4. `figure_4_segmentation_architectures.png` — four segmentation architectures.
5. `figure_5_width_measurement.png` — mask-to-width measurement process.
6. `figure_6_training_curves.png` — training and validation curves.
7. `figure_7_qualitative_comparison.png` — aligned qualitative mask comparison.
8. `figure_8_metric_comparison.png` — segmentation metric comparison.

The scripts do not fabricate missing experimental data. If a history, metric, or prediction file is unavailable, generation stops with an actionable error message.

## Generating tables

Generate the published/reference tables:

```bash
python Segmentation/enhanced/generate_tables.py \
  --config Segmentation/enhanced/config.yaml \
  --static
```

Generate the four-model segmentation comparison after all experiment results are available:

```bash
python Segmentation/enhanced/generate_tables.py \
  --config Segmentation/enhanced/config.yaml \
  --results
```

Tables are written in both Markdown and CSV formats under `outputs/tables/`:

- Table 1 — image-acquisition devices.
- Table 2 — classification dataset distribution.
- Table 3 — published classification results.
- Table 4 — four-model segmentation comparison.
- Table 5 — published crack-width measurements.

Published results and reproduced results are always stored as separate rows. Missing experimental values are never replaced with published values or placeholders.

## Evaluation policy

The extension follows these rules:

- Metrics are calculated from a global pixel-level confusion matrix.
- Report Accuracy, IoU, Precision, Recall, and F1.
- Accuracy must not be interpreted alone because background pixels dominate crack images.
- The probability threshold is selected using the validation set and frozen before test evaluation.
- Multiple COCO annotations for one image are merged into a single binary ground-truth mask.
- Multiple YOLO instance masks are merged into a single binary prediction before evaluation.
- The final crack-width calculation receives a binary mask, not a bounding box or an instance-mask list.
- Published and reproduced results remain clearly separated.

## Verification before committing

Review all repository changes:

```bash
git status
git diff --stat
git diff
```

Add only the intended source and documentation files:

```bash
git add AGENTS.md README.md requirements-extension.txt Segmentation/enhanced
git commit -m "Add U-Net++ and YOLOv8-Seg experiments"
```

Review large datasets, checkpoints, and generated outputs before adding them to Git. They should normally be excluded with `.gitignore` or stored using an appropriate artifact-storage solution.

## References

- Nyathi, M. A., Bai, J., & Wilson, I. D. (2024). *Deep Learning for Concrete Crack Detection and Measurement*.
- The supplied paper template is stored at `docs/source-paper-template.md`.
- Mandatory instructions for coding agents are provided in `AGENTS.md`.
