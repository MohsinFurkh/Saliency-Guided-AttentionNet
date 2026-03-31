"""
data.py
=======
Dataset utilities for the SGAN project (Sections 3.5.1 & 3.5.2):

  - load_and_preprocess_image()  — decode + resize + normalise a single image
  - preprocess_dataset()         — MobileNetV2 input scaling [0,1] → [-1,1]
  - compute_class_weights()      — inverse-frequency class balancing
  - augment_fn()                 — paired fg/bg augmentation
  - build_tf_dataset()           — assemble a batched tf.data.Dataset
  - load_dataset()               — scan a directory tree and load all images
"""

import os
import glob

import numpy as np
import tensorflow as tf
from tensorflow.keras.applications.mobilenet_v2 import preprocess_input

from config import IMG_SIZE, IMG_SHAPE, BATCH_SIZE, IMAGE_EXTENSIONS, CLASS_FOLDERS


# =============================================================================
# Single-image loading
# =============================================================================

def load_and_preprocess_image(path, target_size=IMG_SIZE):
    """
    Decode an image file, resize to `target_size`, and scale to [0, 1].

    Args:
        path        : str — absolute path to the image file.
        target_size : (H, W) tuple. Default IMG_SIZE.

    Returns:
        np.ndarray of shape (H, W, 3), dtype float32, values in [0, 1].
    """
    raw = tf.io.read_file(path)
    img = tf.image.decode_image(raw, channels=3, expand_animations=False)
    img = tf.image.resize(img, target_size)
    img = tf.cast(img, tf.float32) / 255.0
    return img.numpy()


# =============================================================================
# Dataset-level preprocessing
# =============================================================================

def preprocess_dataset(images):
    """
    Scale a [0, 1] float32 array to the [-1, 1] range expected by MobileNetV2.

    Args:
        images : np.ndarray (N, H, W, 3) in [0, 1].

    Returns:
        np.ndarray (N, H, W, 3) in [-1, 1].
    """
    return preprocess_input(images * 255.0)


def compute_class_weights(labels):
    """
    Compute inverse-frequency class weights for binary classification.

    Args:
        labels : np.ndarray of int (N,) with values in {0, 1}.

    Returns:
        dict {class_index: weight} suitable for Keras `class_weight` argument.
    """
    n = len(labels)
    classes, counts = np.unique(labels, return_counts=True)
    return {int(c): n / (2 * cnt) for c, cnt in zip(classes, counts)}


# =============================================================================
# Augmentation
# =============================================================================

def augment_fn(fg, bg):
    """
    Apply identical random augmentations to a paired fg/bg image tuple.

    Augmentations (each applied with 50 % probability):
        - Horizontal flip
        - Vertical flip
        - Additive brightness jitter ∈ [−0.1, 0.1]

    Args:
        fg, bg : tf.Tensor (H, W, 3) in [0, 1].

    Returns:
        Augmented (fg, bg) tensors.
    """
    if tf.random.uniform(()) > 0.5:
        fg = tf.image.flip_left_right(fg)
        bg = tf.image.flip_left_right(bg)
    if tf.random.uniform(()) > 0.5:
        fg = tf.image.flip_up_down(fg)
        bg = tf.image.flip_up_down(bg)
    delta = tf.random.uniform((), -0.1, 0.1)
    fg    = tf.clip_by_value(fg + delta, 0.0, 1.0)
    bg    = tf.clip_by_value(bg + delta, 0.0, 1.0)
    return fg, bg


# =============================================================================
# tf.data pipeline
# =============================================================================

def build_tf_dataset(fg_images, bg_images, labels,
                     batch_size=BATCH_SIZE, augment=False, shuffle=False):
    """
    Build a batched, optionally augmented tf.data.Dataset.

    Args:
        fg_images  : np.ndarray (N, H, W, 3) — foreground saliency inputs.
        bg_images  : np.ndarray (N, H, W, 3) — background saliency inputs.
        labels     : np.ndarray (N,) int — binary class labels.
        batch_size : int. Default BATCH_SIZE.
        augment    : bool — apply augment_fn if True.
        shuffle    : bool — shuffle before batching if True.

    Returns:
        tf.data.Dataset yielding ({'fg_input': …, 'bg_input': …}, label) batches.
    """
    ds = tf.data.Dataset.from_tensor_slices(
        ({'fg_input': fg_images, 'bg_input': bg_images}, labels)
    )

    if shuffle:
        ds = ds.shuffle(buffer_size=len(labels), seed=42)

    if augment:
        def _augment_map(inputs, label):
            fg, bg = augment_fn(inputs['fg_input'], inputs['bg_input'])
            fg.set_shape(IMG_SHAPE)
            bg.set_shape(IMG_SHAPE)
            return {'fg_input': fg, 'bg_input': bg}, label

        ds = ds.map(_augment_map, num_parallel_calls=tf.data.AUTOTUNE)

    return ds.batch(batch_size).prefetch(tf.data.AUTOTUNE)


# =============================================================================
# Full dataset loader
# =============================================================================

def load_dataset(data_dir, class_folders=CLASS_FOLDERS,
                 extensions=IMAGE_EXTENSIONS):
    """
    Scan `data_dir` for images in each class subfolder and load them.

    Args:
        data_dir      : str — root directory containing class subfolders.
        class_folders : list of str — subfolder names, index = label.
        extensions    : tuple of glob patterns for image file types.

    Returns:
        images : np.ndarray (N, H, W, 3) float32, MobileNetV2-scaled [-1, 1].
        labels : np.ndarray (N,) int32.
    """
    paths, labels = [], []

    for label_idx, cls in enumerate(class_folders):
        cls_dir = os.path.join(data_dir, cls)
        for ext in extensions:
            for p in glob.glob(os.path.join(cls_dir, ext)):
                paths.append(p)
                labels.append(label_idx)

    labels = np.array(labels, dtype=np.int32)

    print(f"  Found {len(paths)} images — "
          f"Benign: {(labels == 0).sum()}, "
          f"Malignant: {(labels == 1).sum()}")

    images = np.array(
        [load_and_preprocess_image(p) for p in paths], dtype=np.float32
    )
    images = preprocess_dataset(images)

    print(f"  Image array shape: {images.shape}  "
          f"Range: [{images.min():.3f}, {images.max():.3f}]")

    return images, labels
