# MIAS Mammography – Binary Classification (ITRI626 Group 8)

End‑to‑end pipeline to train, evaluate, and use a binary classifier (Normal vs Abnormal) on the MIAS mammography dataset using TensorFlow/Keras with EfficientNetB0. The project prepares the dataset, trains with two‑phase fine‑tuning, evaluates with standard metrics, and generates Grad‑CAM visualizations.

This README documents exactly how to set up, run, and extend the codebase in an industry‑ready way.

## Project Highlights

- Dataset preparation from raw MIAS files with ROI cropping and class balancing.
- EfficientNetB0 transfer learning (ImageNet weights) with staged fine‑tuning.
- Reproducible training/evaluation pipeline with AUC/ROC, confusion matrix, reports, and Grad‑CAMs.
- Clean project structure with configurable paths and hyperparameters.

## Repository Layout

```
AI_Project_MIAS/
  config.py            # Paths, image size, batch size, epochs, seed
  data_prep.py         # Prepare dataset (parse Info.txt, crop/resize, split, oversample)
  datasets.py          # tf.data loaders with augmentation
  models.py            # EfficientNetB0 binary head
  train.py             # Two‑phase training (head → fine‑tune)
  evaluate.py          # Metrics, ROC/AUC, confusion matrix, misclassified grid, reports
  gradcam.py           # Grad‑CAM overlays for misclassified examples
  predict.py           # Single‑image prediction CLI
  main.py              # Menu to run pipeline or single‑image prediction
  requirements.txt     # Python dependencies
  reports/             # Generated reports/figures (git‑ignored figures)
  data/                # Dataset workspace (git‑ignored)
  models/              # Saved model artifacts (git‑ignored *.keras)
```

Important: `data/` and `models/` are intentionally git‑ignored (see `.gitignore`). You must create and populate these locally.

## Prerequisites

- Python 3.9 – 3.11
- pip, virtualenv/venv
- CPU is sufficient; GPU is optional.

## Quick Start (Windows PowerShell)

1) Create and activate a virtual environment

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
```

2) Install dependencies

```powershell
pip install -r requirements.txt
```

3) Download dataset and place under the expected structure

- Kaggle dataset (MIAS Mammography): https://www.kaggle.com/datasets/kmader/mias-mammography
- Create folders and place the extracted files as follows:

```
AI_Project_MIAS/
  data/
    raw/
      all-mias/
        Info.txt                # required
        mdbXXX.pgm              # original MIAS images (and/or jpg/png)
        ...
```

Notes
- The code searches for `Info.txt` in `data/raw/all-mias/` (preferred) or `data/raw/`.
- Images can be `.pgm`, `.png`, `.jpg`, `.jpeg`, `.bmp` (case‑insensitive).

4) (Optional) Use a pre‑trained project model to skip training

- If you have `best_model_binary.keras` from a prior run, place it at:
  `AI_Project_MIAS/models/best_model_binary.keras`
- This path is git‑ignored and used by `predict.py` and menu option 2.

5) Run the project

```powershell
python main.py
```

Then choose:
- 1 → Full pipeline: prepare data → train → evaluate → Grad‑CAM → save model
- 2 → Predict on a single image using a saved model

## Quick Start (macOS/Linux)

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python main.py
```

## What the Pipeline Does

1) Prepare dataset (`data_prep.py`)
- Parse MIAS `Info.txt`, match to images, crop ROI (or center), resize to `IMG_SIZE`.
- Split into `train_bin/` and `test_bin/` with classes `abnormal/` and `normal/`.
- Oversample the minority class in training for balance.

2) Load datasets (`datasets.py`)
- Apply on‑the‑fly augmentation: RandomFlip, RandomRotation, RandomZoom, RandomContrast.

3) Train (`train.py` + `models.py`)
- Phase 1: train classification head (base frozen).
- Phase 2: fine‑tune deeper layers (excl. BatchNorm) at a lower LR.

4) Evaluate (`evaluate.py`)
- Save confusion matrix, ROC curve/AUC, classification report, dataset summary.
- Create a grid of misclassified examples (grayscale).

5) Explainability (`gradcam.py`)
- Generate Grad‑CAM overlays for misclassified samples.

6) Save model
- Saved at `models/best_model_binary.keras`.

## Outputs and Artifacts

- `models/best_model_binary.keras` – trained model (git‑ignored)
- `reports/results_binary.txt` – Keras metrics + Sklearn AUC
- `reports/dataset_summary.txt` – dataset split, sizes, hyperparameters
- `reports/figures/` – plots: `confusion_matrix_binary.png`, `roc_curve_binary.png`, `misclassified_examples.png`, `gradcam_*.png`

## Single‑Image Prediction (CLI)

- If a trained model exists at `models/best_model_binary.keras`:

```powershell
python predict.py path\to\image.png
```

The script prints Normal/Abnormal, and probabilities.

## Configuration

Adjust settings in `config.py`:
- Paths: `DATA_DIR`, `RAW_DIR`, `TRAIN_DIR`, `TEST_DIR`, `MODEL_DIR`
- Data/Train: `IMG_SIZE`, `BATCH_SIZE`, `TEST_RATIO`, `EPOCHS_P1`, `EPOCHS_P2`, `SEED`

Changes propagate across the pipeline. Ensure the dataset is re‑prepared if you modify image size or splits.

## Troubleshooting

- Info.txt not found: Ensure it is placed at `data/raw/all-mias/Info.txt`.
- No images matched: Confirm filenames look like `mdbXXX.*` under `data/raw/all-mias/` (subfolders allowed).
- Out‑of‑memory on CPU: Reduce `BATCH_SIZE` in `config.py` and retry.
- Missing model for prediction: Train via menu option 1 or place `models/best_model_binary.keras`.
- TensorFlow install on Windows: CPU‑only is acceptable; ensure Python version is supported by the pinned TensorFlow version in `requirements.txt`.

## Notes on .gitignore

- `data/` and `models/*.keras` are intentionally git‑ignored. Keep data and large model files out of Git.
- If you need to share a trained model, distribute the `.keras` file separately and instruct recipients to place it under `AI_Project_MIAS/models/`.

## License

MIT License (see `LICENSE`).

