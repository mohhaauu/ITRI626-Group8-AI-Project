import tensorflow as tf
from tensorflow.keras import layers
from tensorflow.keras.applications import efficientnet

from config import IMG_SIZE

def build_efficientnet_binary():
    base = tf.keras.applications.EfficientNetB0(
        include_top=False,
        input_shape=(IMG_SIZE[0], IMG_SIZE[1], 3),
        weights="imagenet"
    )
    base.trainable = False

    inputs = layers.Input(shape=(IMG_SIZE[0], IMG_SIZE[1], 3))
    x = layers.Lambda(efficientnet.preprocess_input, name="effnet_preprocess")(inputs)
    x = base(x, training=False)
    x = layers.GlobalAveragePooling2D()(x)
    x = layers.Dropout(0.35)(x)
    outputs = layers.Dense(1, activation="sigmoid")(x)

    model = tf.keras.Model(inputs, outputs, name="EffNetB0_MIAS_Binary")
    return model, base
