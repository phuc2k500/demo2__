# Concrete Crack Segmentation with U-Net++ and YOLOv8-Seg

A deep-learning project for concrete crack segmentation and crack-width measurement using four segmentation models:

- Custom U-Net
- Custom FCN
- U-Net++
- YOLOv8-Seg

The models are evaluated on the same dataset splits using pixel-level Accuracy, IoU, Precision, Recall, and F1-score. The best segmentation mask can then be passed to the skeletonisation, distance-transform, and laser-calibration stages for crack-width measurement.

## Features

- Standard U-Net++ with nested skip connections.
- YOLOv8 instance segmentation with merged binary-mask output.
- COCO segmentation to YOLO polygon conversion.
- Validation-based mask-threshold selection.
- Global pixel-level segmentation metrics.
- Reproducible configuration and environment snapshots.
- Training histories, checkpoints, metrics, and predicted masks.
- Automatic generation of Figures 1–8 and Tables 1–5.

## Project structure

```text
DL-Concrete-Crack-Detection/
├── Classification/
├── Measurement/
├── Segmentation/
│   ├── train/
│   ├── valid/
│   ├── test/
│   ├── Custom U-Net.py
│   ├── Custom FCN.py
│   └── enhanced/
│       ├── config.yaml
│       ├── common.py
│       ├── train_baseline.py
│       ├── unetpp.py
│       ├── train_unetpp.py
│       ├── prepare_yolo.py
│       ├── train_yolov8_seg.py
│       ├── generate_figures.py
│       ├── generate_tables.py
│       ├── run_experiments.py
│       └── tests/
├── README.md
├── requirements-extension.txt
└── outputs/
```

## Requirements

Python **3.10 or newer** is recommended. The models have been ported to **PyTorch** for full GPU acceleration on Windows.

Create a virtual environment:

```bash
python -m venv .venv
```

### Windows PowerShell

```powershell
.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements-extension.txt
```

### Linux or macOS

```bash
source .venv/bin/activate
python -m pip install --upgrade pip
pip install -r requirements-extension.txt
```

## Dataset

The default configuration expects three COCO-format splits:

```text
Segmentation/train/_annotations.coco.json
Segmentation/valid/_annotations.coco.json
Segmentation/test/_annotations.coco.json
```

Dataset paths and training settings can be changed in:

```text
Segmentation/enhanced/config.yaml
```

Default split configuration:

```yaml
data:
  train_dir: "Segmentation/train"
  valid_dir: "Segmentation/valid"
  test_dir: "Segmentation/test"
```

All segmentation models should use the same training, validation, and test splits. The validation set is used for early stopping and threshold selection. The test set is used only for final evaluation.

## Run the complete workflow

```bash
python Segmentation/enhanced/run_experiments.py \
  --config Segmentation/enhanced/config.yaml
```

This command:

1. Prepares the YOLO data format.
2. Trains Custom U-Net (reproduced baseline).
3. Trains Custom FCN (reproduced baseline).
4. Trains U-Net++.
5. Trains and evaluates YOLOv8-Seg.
6. Generates static figures and tables.
7. Generates final result figures and tables (including Table 4).

## Run individual stages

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

### Train Custom U-Net

```bash
python Segmentation/enhanced/train_baseline.py \
  --config Segmentation/enhanced/config.yaml \
  --model custom_unet
```

### Train Custom FCN

```bash
python Segmentation/enhanced/train_baseline.py \
  --config Segmentation/enhanced/config.yaml \
  --model custom_fcn
```

### Train U-Net++

```bash
python Segmentation/enhanced/train_unetpp.py \
  --config Segmentation/enhanced/config.yaml
```

### Convert COCO labels to YOLO segmentation format

```bash
python Segmentation/enhanced/prepare_yolo.py \
  --config Segmentation/enhanced/config.yaml
```

### Train YOLOv8-Seg

```bash
python Segmentation/enhanced/train_yolov8_seg.py \
  --config Segmentation/enhanced/config.yaml
```

Ultralytics may download `yolov8n-seg.pt` during the first run, so an internet connection may be required.

## Quick test

Before running the full experiment, the epoch limits can temporarily be reduced in `config.yaml`:

```yaml
training:
  custom_unet:
    epochs: 2
    patience: 2
  custom_fcn:
    epochs: 2
    patience: 2
  unetpp:
    epochs: 2
    patience: 2
  yolov8_seg:
    epochs: 2
    patience: 2
```

Restore the intended settings before collecting final results:

```yaml
training:
  custom_unet:
    epochs: 150
    patience: 20
  custom_fcn:
    epochs: 150
    patience: 20
  unetpp:
    epochs: 150
    patience: 20
  yolov8_seg:
    epochs: 150
    patience: 20
```

## Output structure

U-Net++ results:

```text
outputs/unetpp/
├── best_model.pth
├── history.csv
├── metrics.json
├── threshold.json
├── environment.json
├── config.snapshot.yaml
└── predictions/
```

YOLOv8-Seg results:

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

Expected baseline outputs:

```text
outputs/custom_unet/
├── best_model.pth
├── history.csv
├── metrics.json
└── predictions/<image-stem>.png

outputs/custom_fcn/
├── best_model.pth
├── history.csv
├── metrics.json
└── predictions/<image-stem>.png
```

## Metrics format

Each model's `metrics.json` should contain:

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

## Generate result figures

After outputs for all four models are available, run:

```bash
python Segmentation/enhanced/generate_figures.py \
  --config Segmentation/enhanced/config.yaml \
  --results
```

Figures are saved under `outputs/figures/`:

1. Overall methodology.
2. Dataset examples.
3. Custom CNN architecture.
4. Segmentation architecture comparison.
5. Crack-width measurement process.
6. Training and validation curves.
7. Qualitative mask comparison.
8. Segmentation metric comparison.

## Generate result tables

Generate the reference tables:

```bash
python Segmentation/enhanced/generate_tables.py \
  --config Segmentation/enhanced/config.yaml \
  --static
```

Generate the four-model segmentation comparison:

```bash
python Segmentation/enhanced/generate_tables.py \
  --config Segmentation/enhanced/config.yaml \
  --results
```

Tables are saved in Markdown and CSV formats under `outputs/tables/`:

- Table 1: image-acquisition devices.
- Table 2: classification dataset distribution.
- Table 3: published classification results.
- Table 4: segmentation comparison.
- Table 5: published crack-width measurements.

## Evaluation protocol

- Metrics are calculated from a global pixel-level confusion matrix.
- Accuracy, IoU, Precision, Recall, and F1-score are reported.
- Multiple COCO annotations for one image are merged into one ground-truth mask.
- Multiple YOLO instance masks are merged into one binary prediction.
- The probability threshold is selected on the validation set and fixed before test evaluation.
- Published and reproduced results are stored separately.
- Crack-width measurement receives a binary mask rather than a bounding box.

## References

- Nyathi, M. A., Bai, J., & Wilson, I. D. (2024). *Deep Learning for Concrete Crack Detection and Measurement*.
- [Original DL-Concrete-Crack-Detection repository](https://github.com/MrMA-Nyathi/DL-Concrete-Crack-Detection)
