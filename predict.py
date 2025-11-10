# predict.py
"""
Prediction utilities for the trained MIAS mammography model.

- predict_image(path): used programmatically (e.g. from main.py)
- CLI mode: python predict.py path/to/image
"""

import argparse
from pathlib import Path

import numpy as np
from PIL import Image, ImageOps
import tensorflow as tf
from tensorflow.keras.applications import efficientnet

from config import IMG_SIZE, MODEL_DIR


MODEL_PATH = MODEL_DIR / "best_model_binary.keras"

# Training convention:
#   0 = normal
#   1 = abnormal
# Model output is sigmoid -> P(abnormal)
CLASS_LABELS = {0: "normal", 1: "abnormal"}


def load_trained_model():
    """
    Load the trained model with support for the Lambda(preprocess_input) layer.

    We register EfficientNet's preprocess_input as a known function so that
    the .keras model (which contains a Lambda layer) can be deserialized.
    """
    if not MODEL_PATH.exists():
        raise FileNotFoundError(
            f"Model file not found at {MODEL_PATH}. "
            "Run option 1 in main.py to train and save the model first."
        )

    print(f"[INFO] Loading model from {MODEL_PATH}")

    # Important: tell Keras how to resolve the Lambda's function
    custom_objects = {
        "preprocess_input": efficientnet.preprocess_input,
    }

    # For Keras 3 / TF 2.20 safe loading
    model = tf.keras.models.load_model(
        MODEL_PATH,
        custom_objects=custom_objects,
    )
    return model


def preprocess_image_for_model(image_path: Path) -> np.ndarray:
    """
    Preprocess a single image:
    - Load
    - Convert to grayscale
    - Center-crop to square
    - Resize to IMG_SIZE
    - Stack to 3 channels
    - EfficientNet preprocess (same as training)
    """
    if not image_path.exists():
        raise FileNotFoundError(f"Image not found: {image_path}")

    with Image.open(image_path) as im:
        im = ImageOps.exif_transpose(im)
        im = im.convert("L")  # grayscale

        # center-crop to square
        w, h = im.size
        side = min(w, h)
        left = (w - side) // 2
        top = (h - side) // 2
        im = im.crop((left, top, left + side, top + side))

        # resize
        im = im.resize(IMG_SIZE, Image.BILINEAR)

        # stack grayscale -> RGB
        rgb = Image.merge("RGB", (im, im, im))

    arr = np.array(rgb).astype("float32")
    arr = np.expand_dims(arr, axis=0)  # (1, H, W, 3)
    arr = efficientnet.preprocess_input(arr)
    return arr


def predict_image(image_path: str):
    """
    Predict on a single image path and print result.
    Used by main.py's menu (and can also be called directly).
    """
    model = load_trained_model()
    x = preprocess_image_for_model(Path(image_path))

    # sigmoid output = P(abnormal)
    prob_abnormal = float(model.predict(x, verbose=0)[0][0])
    prob_normal = 1.0 - prob_abnormal

    predicted_class = 1 if prob_abnormal >= 0.5 else 0
    predicted_label = CLASS_LABELS[predicted_class]

    print("--------------------------------------------------\n")
    print("\nPrediction Result")
    print("--------------------------------------------------\n")
    print(f"Image        : {image_path}")
    print(f"Predicted    : {predicted_label.upper()}")
    print(f"P(abnormal)  : {prob_abnormal:.4f}")
    print(f"P(normal)    : {prob_normal:.4f}")
    print("--------------------------------------------------\n")


def _cli():
    parser = argparse.ArgumentParser(
        description="Test the trained MIAS mammography model on a single image."
    )
    parser.add_argument(
        "image_path",
        type=str,
        help="Path to the image file (PGM/JPG/PNG, etc.)",
    )
    args = parser.parse_args()
    predict_image(args.image_path)


if __name__ == "__main__":
    _cli()
