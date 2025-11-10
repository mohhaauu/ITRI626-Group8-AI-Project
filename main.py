"""
Menu-based entry point for the MIAS mammography project.

Options:
  1. Run full pipeline: prepare dataset, train, evaluate, Grad-CAM.
  2. Test a single image with the trained model.
  3. Exit.
"""

import sys
import random
import numpy as np
import tensorflow as tf

from config import SEED, MODEL_DIR
from data_prep import prepare_binary_dataset
from datasets import load_datasets
from train import train_two_phase
from evaluate import evaluate_binary
from gradcam import generate_gradcam_examples
from predict import predict_image


def set_seeds():
    """Set seeds for reproducibility."""
    random.seed(SEED)
    np.random.seed(SEED)
    tf.random.set_seed(SEED)


def run_full_pipeline():
    """
    End-to-end experiment:
      - Prepare binary MIAS dataset
      - Load train/test datasets
      - Train EfficientNetB0 (two-phase fine-tuning)
      - Evaluate (metrics, confusion matrix, ROC, misclassified examples)
      - Generate Grad-CAM overlays for misclassified samples
      - Save trained model
    """
    set_seeds()

    print("\n[STEP] Preparing dataset...")
    prepare_binary_dataset()

    print("\n[STEP] Loading datasets...")
    train_ds, test_ds, class_names = load_datasets()
    print("[INFO] Classes:", class_names)

    print("\n[STEP] Training model (two-phase EfficientNetB0)...")
    model, _ = train_two_phase(train_ds, test_ds)

    print("\n[STEP] Evaluating model...")
    eval_data = evaluate_binary(model, test_ds)

    print("\n[STEP] Generating Grad-CAM visualizations for misclassified examples...")
    generate_gradcam_examples(model, eval_data, max_examples=6)

    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    model_path = MODEL_DIR / "best_model_binary.keras"
    model.save(model_path)

    print("\n[INFO] Saved trained model to:", model_path)
    print("[DONE] Full pipeline completed.\n")


def menu_test_single_image():
    """
    Prompt user for an image path and run prediction
    using the already trained model.
    """
    image_path = input("\nEnter path to image file: ").strip()
    if not image_path:
        print("[WARN] No path entered.\n")
        return

    try:
        predict_image(image_path)
    except Exception as e:
        print(f"[ERROR] {e}\n")


def print_menu():
    """Display the main CLI menu."""
    print(
        "\n---------------------------------------------------------------------"
        "\nMIAS Mammography Demo Menu\n"
        "\n---------------------------------------------------------------------\n"
        "1. Run full pipeline (prepare data + train + evaluate + Grad-CAM)\n"
        "2. Test a single image with trained model\n"
        "3. Exit\n"
    )


def main():
    while True:
        print_menu()
        choice = input("Enter your choice [1-3]: ").strip()

        if choice == "1":
            run_full_pipeline()
        elif choice == "2":
            menu_test_single_image()
        elif choice == "3":
            print("Exiting. Bye")
            sys.exit(0)
        else:
            print("[WARN] Invalid choice. Please enter 1, 2, or 3.\n")


if __name__ == "__main__":
    main()
