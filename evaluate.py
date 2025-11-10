# evaluate.py
"""
Model evaluation utilities for the MIAS mammography project.

Responsibilities:
- Compute predictions on test set
- Confusion matrix
- ROC curve + AUC
- Classification report
- Save metrics + dataset summary
- Save a grid of misclassified examples (shown in greyscale)
"""

from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import (
    confusion_matrix,
    classification_report,
    roc_auc_score,
    roc_curve,
)

from config import (
    FIG_DIR,
    REPORTS_DIR,
    TRAIN_DIR,
    TEST_DIR,
    IMG_SIZE,
    TEST_RATIO,
    SEED,
    EPOCHS_P1,
    EPOCHS_P2,
    BATCH_SIZE,
)


def count_by_class(folder: Path):
    if not folder.exists():
        return {}
    return {
        d.name: len(list((folder / d.name).glob("*.jpg")))
        for d in folder.iterdir()
        if d.is_dir()
    }


def _idx_to_label(idx: int) -> str:
    # Convention used in this project:
    # Folders:   'abnormal', 'normal'
    # tf mapping with class_names=['abnormal','normal']:
    #   0 -> abnormal
    #   1 -> normal
    return "abnormal" if idx == 0 else "normal"


def evaluate_binary(model, test_ds):
    """
    Evaluate the binary classifier on the test dataset.

    Returns a dict containing:
        y_true, y_pred, y_prob, cm,
        auc_sklearn, loss, acc, auc_keras, report,
        images, labels
    """
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)

    # ---- Collect predictions + cache images for later visualizations ----
    y_true, y_prob = [], []
    images, labels = [], []

    for xb, yb in test_ds:
        probs = model.predict(xb, verbose=0).ravel()
        y_prob.extend(probs.tolist())
        y_true.extend(yb.numpy().tolist())

        # store raw images/labels for misclassified grid + Grad-CAM
        for i in range(xb.shape[0]):
            images.append(xb[i].numpy())
            labels.append(int(yb[i].numpy()))

    y_true = np.array(y_true, dtype=int)
    y_prob = np.array(y_prob, dtype=float)
    y_pred = (y_prob >= 0.5).astype(int)  # 0=abnormal, 1=normal (since sigmoid predicts P(class=1))

    # ---- Confusion matrix ----
    cm = confusion_matrix(y_true, y_pred)

    plt.figure(figsize=(5.5, 5))
    sns.heatmap(
        cm,
        annot=True,
        fmt="d",
        cmap="Blues",
        xticklabels=["abnormal", "normal"],
        yticklabels=["abnormal", "normal"],
    )
    plt.xlabel("Predicted")
    plt.ylabel("Actual")
    plt.title("Confusion Matrix (Binary)")
    plt.tight_layout()
    plt.savefig(FIG_DIR / "confusion_matrix_binary.png", dpi=200)
    plt.close()

    # ---- ROC / AUC ----
    try:
        auc_sklearn = roc_auc_score(y_true, y_prob)
    except ValueError:
        auc_sklearn = float("nan")

    fpr, tpr, _ = roc_curve(y_true, y_prob)
    plt.figure(figsize=(6, 5))
    plt.plot(fpr, tpr, label=f"AUC={auc_sklearn:.3f}")
    plt.plot([0, 1], [0, 1], "k--", alpha=0.6)
    plt.xlabel("False Positive Rate")
    plt.ylabel("True Positive Rate")
    plt.title("ROC Curve (Binary)")
    plt.legend()
    plt.tight_layout()
    plt.savefig(FIG_DIR / "roc_curve_binary.png", dpi=200)
    plt.close()

    # ---- Classification report ----
    report = classification_report(
        y_true,
        y_pred,
        target_names=["abnormal", "normal"],
        digits=4,
    )
    print(report)

    # ---- Keras evaluate summary ----
    eval_dict = model.evaluate(test_ds, verbose=0, return_dict=True)
    loss = float(eval_dict.get("loss", np.nan))
    acc = float(eval_dict.get("accuracy", np.nan))
    auc_keras = float(eval_dict.get("auc", np.nan))

    # ---- Save textual results ----
    with open(REPORTS_DIR / "results_binary.txt", "w") as f:
        f.write(
            f"Keras evaluate -> loss: {loss:.4f}, accuracy: {acc:.4f}, auc: {auc_keras:.4f}\n"
        )
        f.write(f"Sklearn AUC: {auc_sklearn:.4f}\n\n")
        f.write("Classification report:\n")
        f.write(report)

    # ---- Dataset summary ----
    total_train = sum(count_by_class(TRAIN_DIR).values())
    total_test = sum(count_by_class(TEST_DIR).values())
    summary_text = f"""Dataset Summary (Binary MIAS)
Total images: {total_train + total_test}
Train: {total_train}
Test: {total_test}
Train class distribution: {count_by_class(TRAIN_DIR)}
Test class distribution: {count_by_class(TEST_DIR)}
Train/Test ratio: {1 - TEST_RATIO:.1f}/{TEST_RATIO:.1f}
Random seed: {SEED}
Image size: {IMG_SIZE}
Augmentations: RandomFlip, RandomRotation, RandomZoom, RandomContrast
Model: EfficientNetB0 pretrained on ImageNet
Optimizer: Adam
Phase 1 LR: 1e-3 for {EPOCHS_P1} epochs
Phase 2 LR: 5e-6 for {EPOCHS_P2} epochs
Batch size: {BATCH_SIZE}
Loss: Binary Crossentropy
Metrics: Accuracy, AUC
"""
    with open(REPORTS_DIR / "dataset_summary.txt", "w") as f:
        f.write(summary_text)

    print("[INFO] Saved evaluation artifacts to:", REPORTS_DIR)

    # ---- Misclassified examples (greyscale grid) ----
    images_arr = np.array(images)  # (N, H, W, 3) floats
    mis_idx = np.where(y_pred != y_true)[0]
    print(f"[INFO] Total misclassified: {len(mis_idx)}")

    if len(mis_idx) > 0:
        max_examples = min(6, len(mis_idx))
        rows, cols = 2, 3

        plt.figure(figsize=(cols * 3, rows * 3))
        for i, idx in enumerate(mis_idx[:max_examples]):
            img = images_arr[idx]

            # images are 3-channel grayscale (all channels equal) -> take one channel
            gray = img[..., 0]  # shape (H, W)

            true_label = _idx_to_label(y_true[idx])
            pred_label = _idx_to_label(y_pred[idx])

            plt.subplot(rows, cols, i + 1)
            plt.imshow(gray, cmap="gray")
            plt.title(f"True: {true_label}\nPred: {pred_label}", fontsize=9)
            plt.axis("off")

        plt.tight_layout()
        mis_path = FIG_DIR / "misclassified_examples.png"
        plt.savefig(mis_path, dpi=200)
        plt.close()
        print(f"[INFO] Saved misclassified examples grid to: {mis_path}")

    # ---- Return data for further use (e.g., Grad-CAM) ----
    return {
        "y_true": y_true,
        "y_pred": y_pred,
        "y_prob": y_prob,
        "cm": cm,
        "auc_sklearn": auc_sklearn,
        "loss": loss,
        "acc": acc,
        "auc_keras": auc_keras,
        "report": report,
        "images": images_arr,
        "labels": np.array(labels, dtype=int),
    }
