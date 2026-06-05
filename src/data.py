"""Dataset loading and image preprocessing utilities."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import tensorflow as tf
from PIL import Image, ImageOps

from .constants import IMAGE_SIZE, NUM_CLASSES

AUTOTUNE = tf.data.AUTOTUNE


def build_datasets(
    train_dir: str | Path,
    test_dir: str | Path,
    image_size: tuple[int, int] = IMAGE_SIZE,
    batch_size: int = 64,
    validation_split: float = 0.2,
    seed: int = 42,
) -> tuple[tf.data.Dataset, tf.data.Dataset, tf.data.Dataset]:
    """Load directory-based GTSRB data with a reproducible validation split."""
    common = {
        "labels": "inferred",
        "label_mode": "int",
        "image_size": image_size,
        "batch_size": batch_size,
    }
    train_ds = tf.keras.utils.image_dataset_from_directory(
        train_dir,
        validation_split=validation_split,
        subset="training",
        seed=seed,
        shuffle=True,
        **common,
    )
    val_ds = tf.keras.utils.image_dataset_from_directory(
        train_dir,
        validation_split=validation_split,
        subset="validation",
        seed=seed,
        shuffle=True,
        **common,
    )
    test_ds = tf.keras.utils.image_dataset_from_directory(
        test_dir,
        shuffle=False,
        **common,
    )
    return (
        train_ds.prefetch(AUTOTUNE),
        val_ds.prefetch(AUTOTUNE),
        test_ds.prefetch(AUTOTUNE),
    )


def build_gtsrb_datasets(
    dataset_root: str | Path,
    image_size: tuple[int, int] = IMAGE_SIZE,
    batch_size: int = 64,
    validation_split: float = 0.2,
    seed: int = 42,
) -> tuple[tf.data.Dataset, tf.data.Dataset, tf.data.Dataset]:
    """Load the common Kaggle GTSRB layout (Train folders + flat Test folder)."""
    root = Path(dataset_root)
    train_dir = root / "Train"
    test_csv = root / "Test.csv"
    if not train_dir.is_dir() or not test_csv.exists():
        raise FileNotFoundError(
            f"Structure GTSRB introuvable dans {root}. Attendu: Train/ et Test.csv."
        )

    common = {
        "labels": "inferred",
        "label_mode": "int",
        "class_names": [str(index) for index in range(NUM_CLASSES)],
        "image_size": image_size,
        "batch_size": batch_size,
    }
    train_ds = tf.keras.utils.image_dataset_from_directory(
        train_dir,
        validation_split=validation_split,
        subset="training",
        seed=seed,
        shuffle=True,
        **common,
    )
    val_ds = tf.keras.utils.image_dataset_from_directory(
        train_dir,
        validation_split=validation_split,
        subset="validation",
        seed=seed,
        shuffle=True,
        **common,
    )

    test_frame = pd.read_csv(test_csv)
    paths = [str(root / relative_path) for relative_path in test_frame["Path"]]
    labels = test_frame["ClassId"].astype("int32").to_numpy()
    test_ds = tf.data.Dataset.from_tensor_slices((paths, labels))

    def decode(path: tf.Tensor, label: tf.Tensor) -> tuple[tf.Tensor, tf.Tensor]:
        image = tf.io.decode_image(
            tf.io.read_file(path), channels=3, expand_animations=False
        )
        image.set_shape([None, None, 3])
        image = tf.image.resize(image, image_size)
        return image, label

    test_ds = test_ds.map(decode, num_parallel_calls=AUTOTUNE).batch(batch_size)
    return (
        train_ds.prefetch(AUTOTUNE),
        val_ds.prefetch(AUTOTUNE),
        test_ds.prefetch(AUTOTUNE),
    )


def prepare_uploaded_image(
    image: Image.Image, image_size: tuple[int, int] = IMAGE_SIZE
) -> tuple[Image.Image, np.ndarray]:
    """Correct orientation, convert to RGB and create a model-ready batch."""
    display_image = ImageOps.exif_transpose(image).convert("RGB")
    resized = display_image.resize(image_size, Image.Resampling.LANCZOS)
    batch = np.expand_dims(np.asarray(resized, dtype=np.float32), axis=0)
    return display_image, batch
