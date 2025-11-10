import tensorflow as tf
from tensorflow.keras import layers

from config import TRAIN_DIR, TEST_DIR, IMG_SIZE, BATCH_SIZE, SEED

AUTOTUNE = tf.data.AUTOTUNE

def get_data_augmentation():
    return tf.keras.Sequential([
        layers.RandomFlip("horizontal"),
        layers.RandomRotation(0.04),
        layers.RandomZoom(0.08),
        layers.RandomContrast(0.08),
    ], name="augmentation")


def load_datasets():
    aug = get_data_augmentation()

    train_raw = tf.keras.utils.image_dataset_from_directory(
        TRAIN_DIR,
        image_size=IMG_SIZE,
        batch_size=BATCH_SIZE,
        labels="inferred",
        class_names=['abnormal', 'normal'],
        seed=SEED,
    )

    test_raw = tf.keras.utils.image_dataset_from_directory(
        TEST_DIR,
        image_size=IMG_SIZE,
        batch_size=BATCH_SIZE,
        labels="inferred",
        class_names=['abnormal', 'normal'],
        shuffle=False,
    )

    def prep_train(x, y):
        x = tf.cast(x, tf.float32)
        x = aug(x, training=True)
        return x, y

    def prep_eval(x, y):
        x = tf.cast(x, tf.float32)
        return x, y

    train_ds = train_raw.map(prep_train, num_parallel_calls=AUTOTUNE).prefetch(AUTOTUNE)
    test_ds = test_raw.map(prep_eval, num_parallel_calls=AUTOTUNE).prefetch(AUTOTUNE)

    return train_ds, test_ds, ['abnormal', 'normal']
