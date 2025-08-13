# utils.py
import tensorflow as tf

IMG_SIZE = (224, 224)
BATCH_SIZE = 32

def load_datasets_from_directory(data_dir, val_split=0.2, seed=42):
    """
    Load train and validation datasets from a single directory,
    split by validation ratio, and resize images to IMG_SIZE.
    """
    train_data = tf.keras.preprocessing.image_dataset_from_directory(
        data_dir,
        image_size=IMG_SIZE,
        batch_size=BATCH_SIZE,
        validation_split=val_split,
        subset='training',
        seed=seed
    )

    valid_data = tf.keras.preprocessing.image_dataset_from_directory(
        data_dir,
        image_size=IMG_SIZE,
        batch_size=BATCH_SIZE,
        validation_split=val_split,
        subset='validation',
        seed=seed
    )

    return train_data, valid_data


def get_data_augmentation():
    """
    Returns a tf.keras.Sequential model for data augmentation,
    exactly as used in your Colab notebook.
    """
    return tf.keras.Sequential([
        tf.keras.layers.Rescaling(1./255),
        tf.keras.layers.RandomFlip("horizontal"),
        tf.keras.layers.RandomRotation(0.1),
        tf.keras.layers.RandomZoom(0.1),
        tf.keras.layers.RandomTranslation(0.1, 0.1)
    ])

