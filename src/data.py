import os
import random
from typing import List, Tuple

import tensorflow as tf
from .config import DATA_DIR, CLASS_NAMES, IMG_HEIGHT, IMG_WIDTH, BATCH_SIZE


def _get_filepaths_and_labels(
    data_dir: str,
    class_names: List[str],
) -> Tuple[List[str], List[int]]:
    filepaths = []
    labels = []

    for idx, class_name in enumerate(class_names):
        class_dir = os.path.join(data_dir, class_name)
        if not os.path.isdir(class_dir):
            raise FileNotFoundError(f"No se encontró la carpeta: {class_dir}")

        for fname in os.listdir(class_dir):
            if fname.lower().endswith((".jpg", ".jpeg", ".png")):
                filepaths.append(os.path.join(class_dir, fname))
                labels.append(idx)

    combined = list(zip(filepaths, labels))
    random.shuffle(combined)
    filepaths, labels = zip(*combined)

    return list(filepaths), list(labels)


def _preprocess_image(path: tf.Tensor, label: tf.Tensor):
    image = tf.io.read_file(path)
    image = tf.image.decode_jpeg(image, channels=3)
    image = tf.image.resize(image, [IMG_HEIGHT, IMG_WIDTH])
    return image, label


def _configure_dataset(ds: tf.data.Dataset, training: bool = False):
    AUTOTUNE = tf.data.AUTOTUNE
    if training:
        ds = ds.shuffle(1000)
    ds = ds.map(_preprocess_image, num_parallel_calls=AUTOTUNE)
    ds = ds.batch(BATCH_SIZE).prefetch(AUTOTUNE)
    return ds


def create_datasets(
    train_split: float = 0.7,
    val_split: float = 0.2,
):
    filepaths, labels = _get_filepaths_and_labels(DATA_DIR, CLASS_NAMES)
    total = len(filepaths)
    if total == 0:
        raise ValueError(f"No se encontraron imágenes en {DATA_DIR}")

    train_end = int(total * train_split)
    val_end = train_end + int(total * val_split)

    train_paths = filepaths[0:train_end]
    train_labels = labels[0:train_end]

    val_paths = filepaths[train_end:val_end]
    val_labels = labels[train_end:val_end]

    test_paths = filepaths[val_end:]
    test_labels = labels[val_end:]

    train_ds = tf.data.Dataset.from_tensor_slices((train_paths, train_labels))
    val_ds = tf.data.Dataset.from_tensor_slices((val_paths, val_labels))
    test_ds = tf.data.Dataset.from_tensor_slices((test_paths, test_labels))

    train_ds = _configure_dataset(train_ds, training=True)
    val_ds = _configure_dataset(val_ds, training=False)
    test_ds = _configure_dataset(test_ds, training=False)

    print(f"Total imágenes: {total}")
    print(f"Train: {len(train_paths)} | Val: {len(val_paths)} | Test: {len(test_paths)}")

    return train_ds, val_ds, test_ds
