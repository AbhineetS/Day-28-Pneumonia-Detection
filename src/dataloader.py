"""
dataloader.py
Utilities to create tf.data datasets for pneumonia X-rays using
tf.keras.utils.image_dataset_from_directory plus on-the-fly augmentation.
"""

import os
from typing import Tuple
import tensorflow as tf


AUTOTUNE = tf.data.AUTOTUNE

def get_image_datasets(
    data_dir: str,
    img_size: Tuple[int, int] = (224, 224),
    batch_size: int = 32,
    validation_split: float = 0.2,
    seed: int = 123,
) -> Tuple[tf.data.Dataset, tf.data.Dataset]:
    """
    Load image datasets from directory with structure:
        data_dir/
            train/
                NORMAL/
                PNEUMONIA/
            val/
                NORMAL/
                PNEUMONIA/
    Or if using a single dir, we use image_dataset_from_directory's split.

    Returns: (train_ds, val_ds) preprocessed & batched
    """
    # Prefer explicit train/val folders; otherwise use split param
    train_dir = os.path.join(data_dir, "train")
    val_dir = os.path.join(data_dir, "val")

    if os.path.isdir(train_dir) and os.path.isdir(val_dir):
        train_ds = tf.keras.utils.image_dataset_from_directory(
            train_dir,
            labels="inferred",
            label_mode="categorical",
            batch_size=batch_size,
            image_size=img_size,
            shuffle=True,
            seed=seed,
        )
        val_ds = tf.keras.utils.image_dataset_from_directory(
            val_dir,
            labels="inferred",
            label_mode="categorical",
            batch_size=batch_size,
            image_size=img_size,
            shuffle=False,
        )
    else:
        # fallback: single directory with split
        train_ds = tf.keras.utils.image_dataset_from_directory(
            data_dir,
            labels="inferred",
            label_mode="categorical",
            validation_split=validation_split,
            subset="training",
            seed=seed,
            batch_size=batch_size,
            image_size=img_size,
            shuffle=True,
        )
        val_ds = tf.keras.utils.image_dataset_from_directory(
            data_dir,
            labels="inferred",
            label_mode="categorical",
            validation_split=validation_split,
            subset="validation",
            seed=seed,
            batch_size=batch_size,
            image_size=img_size,
            shuffle=False,
        )

    # Standardization layer: scaling to [0,1]
    normalization_layer = tf.keras.layers.Rescaling(1.0 / 255)

    # Simple augmentation pipeline for training
    data_augmentation = tf.keras.Sequential(
        [
            tf.keras.layers.RandomFlip("horizontal"),
            tf.keras.layers.RandomRotation(0.04),
            tf.keras.layers.RandomZoom(0.06),
        ],
        name="data_augmentation",
    )

    def prepare(ds: tf.data.Dataset, training: bool = False) -> tf.data.Dataset:
        ds = ds.map(lambda x, y: (normalization_layer(x), y), num_parallel_calls=AUTOTUNE)
        if training:
            ds = ds.map(lambda x, y: (data_augmentation(x, training=True), y), num_parallel_calls=AUTOTUNE)
            ds = ds.shuffle(2048)
        return ds.cache().prefetch(AUTOTUNE)

    train_ds = prepare(train_ds, training=True)
    val_ds = prepare(val_ds, training=False)

    return train_ds, val_ds