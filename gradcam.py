from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt
from PIL import Image
import tensorflow as tf

from tensorflow.keras.applications import efficientnet
from config import FIG_DIR


def _find_last_conv_layer(model):
    # prefer inside EfficientNet base if present
    eff_base = None
    try:
        eff_base = model.get_layer("efficientnetb0")
    except Exception:
        pass

    if eff_base is not None:
        for layer in reversed(eff_base.layers):
            if isinstance(layer, tf.keras.layers.Conv2D):
                return layer, eff_base

    # fallback: search whole model
    for layer in reversed(model.layers):
        if isinstance(layer, tf.keras.layers.Conv2D):
            return layer, None

    raise RuntimeError("No Conv2D layer found for Grad-CAM.")


def generate_gradcam_examples(model, eval_data: dict, max_examples: int = 6):
    """
    Uses stored images / predictions from eval_data to plot Grad-CAM overlays
    for misclassified examples.
    """
    images = eval_data["images"]       # (N, H, W, 3)
    y_true = eval_data["y_true"]
    y_pred = eval_data["y_pred"]

    mis_idx = np.where(y_true != y_pred)[0]
    if len(mis_idx) == 0:
        print("[INFO] No misclassified images for Grad-CAM.")
        return

    last_conv, eff_base = _find_last_conv_layer(model)
    print("[INFO] Using conv layer for Grad-CAM:", last_conv.name)

    if eff_base is not None and last_conv.name in [l.name for l in eff_base.layers]:
        grad_model = tf.keras.models.Model(
            inputs=eff_base.input,
            outputs=[last_conv.output, eff_base.output]
        )
        use_base = True
    else:
        grad_model = tf.keras.models.Model(
            inputs=model.input,
            outputs=[last_conv.output, model.output]
        )
        use_base = False

    FIG_DIR.mkdir(parents=True, exist_ok=True)

    for k, idx in enumerate(mis_idx[:max_examples]):
        orig = images[idx].astype("float32")
        true_label = int(y_true[idx])
        pred_label = int(y_pred[idx])

        inp = tf.expand_dims(orig, axis=0)
        inp = efficientnet.preprocess_input(inp)

        with tf.GradientTape() as tape:
            conv_out, preds = grad_model(inp, training=False)
            if isinstance(preds, (list, tuple)):
                preds = preds[-1]
            # focus on predicted abnormal probability index 0 (binary head)
            loss = preds[:, 0]

        grads = tape.gradient(loss, conv_out)
        if grads is None:
            continue

        pooled_grads = tf.reduce_mean(grads, axis=(0, 1, 2))
        conv_out = conv_out[0]
        heatmap = tf.reduce_sum(conv_out * pooled_grads, axis=-1)
        heatmap = tf.nn.relu(heatmap)
        heatmap = heatmap / (tf.reduce_max(heatmap) + 1e-8)
        heatmap = heatmap.numpy()

        cmap = plt.get_cmap("jet")
        heatmap_rgb = np.uint8(cmap(heatmap)[:, :, :3] * 255)
        heatmap_rgb = np.array(Image.fromarray(heatmap_rgb).resize(
            (orig.shape[1], orig.shape[0])
        ))

        overlay = np.uint8(0.5 * orig + 0.5 * heatmap_rgb)

        plt.figure(figsize=(4, 4))
        plt.imshow(overlay.astype("uint8"))
        plt.title(f"Grad-CAM {k} | True={['abnormal','normal'][true_label]} "
                  f"Pred={['abnormal','normal'][pred_label]}")
        plt.axis("off")
        out_path = FIG_DIR / f"gradcam_{k}_true{true_label}_pred{pred_label}.png"
        plt.savefig(out_path, bbox_inches='tight', dpi=150)
        plt.close()

        print("[INFO] Saved Grad-CAM:", out_path)