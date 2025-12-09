import os
import random
from typing import List, Tuple

import tensorflow as tf

from .config import DATA_DIR, CLASS_NAMES, IMG_HEIGHT, IMG_WIDTH, BATCH_SIZE

RANDOM_SEED = 42
random.seed(RANDOM_SEED)


def _get_filepaths_and_labels(
    data_dir: str,
    class_names: List[str],
) -> Tuple[List[str], List[int]]:
    filepaths = []
    labels = []

    missing_dirs = [cls for cls in class_names if not os.path.isdir(os.path.join(data_dir, cls))]
    if missing_dirs:
        raise FileNotFoundError(
            f"Faltan carpetas de clase en {data_dir}: {', '.join(missing_dirs)}"
        )

    for idx, class_name in enumerate(class_names):
        class_dir = os.path.join(data_dir, class_name)

        for fname in os.listdir(class_dir):
            if fname.lower().endswith((".jpg", ".jpeg", ".png")):
                filepaths.append(os.path.join(class_dir, fname))
                labels.append(idx)

    if not filepaths:
        raise ValueError(f"No se encontraron imágenes en {data_dir}")

    combined = list(zip(filepaths, labels))
    random.shuffle(combined)
    filepaths, labels = zip(*combined)

    return list(filepaths), list(labels)


def _preprocess_image(path: tf.Tensor, label: tf.Tensor):
    image = tf.io.read_file(path)
    image = tf.image.decode_image(image, channels=3, expand_animations=False)
    image.set_shape((None, None, 3))
    image = tf.image.resize(image, [IMG_HEIGHT, IMG_WIDTH])
    image = tf.cast(image, tf.float32)
    return image, label


def _configure_dataset(ds: tf.data.Dataset, training: bool = False):
    AUTOTUNE = tf.data.AUTOTUNE
    if training:
        ds = ds.shuffle(1000, seed=RANDOM_SEED, reshuffle_each_iteration=True)
    ds = ds.map(_preprocess_image, num_parallel_calls=AUTOTUNE)
    ds = ds.batch(BATCH_SIZE).cache().prefetch(AUTOTUNE)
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
