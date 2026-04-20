# NYCU Visual Recognition using Deep Learning 2026 — HW2

- **Student ID:** 111550056
- **Name:** 陳晉祿

## Introduction

This repository implements **digit detection** on an SVHN-style dataset (30,062 train / 3,340 val / 13,068 test images, 10 classes for digits 0–9) for VRDL HW2

The final submission uses **RT-DETR v2** (Real-Time DEtection TRansformer v2) with a **ResNet-50-vd** backbone from `PekingU/rtdetr_v2_r50vd`. Compared to vanilla DETR, RT-DETR v2 adds:

- A **hybrid CNN–transformer encoder** that fuses multi-scale features efficiently.
- **Deformable cross-attention** in the decoder (attends to learned sampling points instead of the full feature map).
- **IoU-aware query selection** for better initial object proposals.

To squeeze additional performance out of a from-scratch encoder/decoder on a small dataset, the submission combines **5-fold cross-validation ensembling**, **multi-scale test-time augmentation (TTA)**, and **EMA (Exponential Moving Average)** weights during training.

## Environment Setup

Tested on Python 3.12 with CUDA 12.8.

```bash
# Clone
git clone https://github.com/Luluboy168/Visual-Recognition-HW2.git
cd Visual-Recognition-HW2

# Create a virtual environment (any of conda / venv / poetry works)
python -m venv .venv
source .venv/bin/activate      # Linux / macOS
# .venv\Scripts\activate       # Windows

# Install dependencies
pip install -r requirements.txt
```

### Dataset layout

Download the dataset from the course link and unpack it into `.data/`:

```
.data/
├── train/                 # 30,062 .png images
├── valid/                 # 3,340 .png images
├── test/                  # 13,068 .png images
├── train.json             # COCO-format annotations
└── valid.json             # COCO-format annotations
```

## Usage

### 1. Create K-fold splits

Merges `train.json` + `valid.json` into a single pool, then writes `fold_i_train.json` / `fold_i_val.json` for `i = 0..K-1`.

```bash
python create_folds.py --data .data --k 5
```

### 2. Train (per fold)

```bash
python train_kfold.py --data .data --fold 0
python train_kfold.py --data .data --fold 1
python train_kfold.py --data .data --fold 2
python train_kfold.py --data .data --fold 3
python train_kfold.py --data .data --fold 4
```

Default hyperparameters (edit the constants at the top of [train_kfold.py](train_kfold.py)):

| Setting | Value |
|---|---|
| Image size | 640×640 |
| Batch size | 28 (×2 grad accum → effective 56) |
| Optimizer | AdamW |
| LR (head/encoder/decoder) | 1e-4 |
| LR (backbone) | 1e-5 |
| Weight decay | 1e-4 |
| Epochs | 20 |
| LR drop | ×0.1 at 80 % of training |
| Gradient clipping | 0.1 |
| EMA decay | 0.999 |
| AMP dtype | bfloat16 |
| Num queries | 300 |

Checkpoints are saved to `.checkpoints_kfold/fold_<i>/best.pt`.

To train a single model (no K-fold) on the full train+val split instead, use:

```bash
python train.py --data .data
```

### 3. Inference (ensemble + TTA)

Run all K fold models on the test set, merge the predictions, and apply per-class NMS. Add `--scales 512 640 768` for multi-scale TTA.

```bash
python inference_kfold.py \
    --data .data \
    --checkpoints .checkpoints_kfold/fold_0/best.pt \
                  .checkpoints_kfold/fold_1/best.pt \
                  .checkpoints_kfold/fold_2/best.pt \
                  .checkpoints_kfold/fold_3/best.pt \
                  .checkpoints_kfold/fold_4/best.pt \
    --scales 512 640 768 \
    --out pred.json
```
To inference a single model (no K-fold), use:

```bash
python inference.py --data .data
```

## Performance Snapshot

![alt text](assets/image.png)
