import tensorflow as tf

from config import EPOCHS_P1, EPOCHS_P2
from models import build_efficientnet_binary


def _compile(model, lr: float):
    model.compile(
        optimizer=tf.keras.optimizers.Adam(lr),
        loss="binary_crossentropy",
        metrics=["accuracy", tf.keras.metrics.AUC(name="auc")]
    )


def train_two_phase(train_ds, val_ds):
    model, base = build_efficientnet_binary()

    callbacks = [
        tf.keras.callbacks.EarlyStopping(
            monitor="val_loss", patience=4, restore_best_weights=True
        ),
        tf.keras.callbacks.ReduceLROnPlateau(
            monitor="val_loss", factor=0.5, patience=2, verbose=1
        ),
    ]

    # Phase 1: train head
    _compile(model, 1e-3)
    print("[INFO] Phase 1 training...")
    hist1 = model.fit(
        train_ds,
        validation_data=val_ds,
        epochs=EPOCHS_P1,
        callbacks=callbacks,
        verbose=1
    )

    # Phase 2: fine-tune deeper layers
    print("[INFO] Phase 2 fine-tuning...")
    for layer in base.layers[-80:]:
        if not isinstance(layer, tf.keras.layers.BatchNormalization):
            layer.trainable = True

    _compile(model, 5e-6)
    hist2 = model.fit(
        train_ds,
        validation_data=val_ds,
        epochs=EPOCHS_P2,
        callbacks=callbacks,
        verbose=1
    )

    return model, (hist1, hist2)