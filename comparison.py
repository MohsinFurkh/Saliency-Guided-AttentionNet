"""
comparison.py
=============
Baseline model training and comparison against SGAN (Section 4):

Pretrained baselines evaluated on BUSI:
    - DenseNet121
    - MobileNetV2
    - InceptionV3
    - ResNet101V2
    - Xception

Each baseline uses:
    - ImageNet-pretrained backbone (frozen)
    - GlobalAveragePooling2D → Dense(512, relu) → BN → Dropout(0.5) → Sigmoid
    - Same stratified K-fold splits, callbacks, and metrics as SGAN

Public API:
    build_baseline_model()  — build one pretrained classifier
    train_baseline()        — K-fold training for one baseline
    run_comparison()        — train ALL baselines + collect metrics
    plot_comparison_table() — publication-style results table PNG
"""

import os

import numpy as np
import tensorflow as tf
import matplotlib.pyplot as plt
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import (
    accuracy_score, f1_score, roc_auc_score,
    recall_score, precision_score, confusion_matrix,
)
from tensorflow.keras import Model
from tensorflow.keras.applications import (
    DenseNet121, MobileNetV2, InceptionV3, ResNet101V2, Xception,
)
from tensorflow.keras.applications import (
    densenet     as densenet_prep,
    mobilenet_v2 as mobilenet_v2_prep,
    inception_v3 as inception_v3_prep,
    resnet_v2    as resnet_v2_prep,
    xception     as xception_prep,
)
from tensorflow.keras.layers import (
    Input, GlobalAveragePooling2D, Dense, Dropout, BatchNormalization,
)
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.callbacks import (
    EarlyStopping, ReduceLROnPlateau, ModelCheckpoint,
)

from config import (
    IMG_SHAPE, BATCH_SIZE, EPOCHS, LR, N_FOLDS, DROPOUT, DENSE_UNITS,
)
from callbacks import TimingCallback
from data import compute_class_weights, build_tf_dataset


# =============================================================================
# Registry: backbone factory + preprocessing function per model name
# =============================================================================

_BACKBONE_REGISTRY = {
    'DenseNet121' : (DenseNet121,  densenet_prep.preprocess_input,     (224, 224)),
    'MobileNetV2' : (MobileNetV2,  mobilenet_v2_prep.preprocess_input, (224, 224)),
    'InceptionV3' : (InceptionV3,  inception_v3_prep.preprocess_input, (299, 299)),
    'ResNet101V2' : (ResNet101V2,  resnet_v2_prep.preprocess_input,    (224, 224)),
    'Xception'    : (Xception,     xception_prep.preprocess_input,     (299, 299)),
}

# Models that require 299×299 input
_299_MODELS = {'InceptionV3', 'Xception'}


# =============================================================================
# Model builder
# =============================================================================

def build_baseline_model(model_name: str, fine_tune: bool = False) -> Model:
    """
    Build a pretrained baseline classifier.

    Architecture:
        ImageNet backbone (frozen or fine-tuned)
        → GlobalAveragePooling2D
        → Dense(512, relu) → BatchNorm → Dropout(0.5)
        → Dense(1, sigmoid)

    Args:
        model_name : One of the keys in _BACKBONE_REGISTRY.
        fine_tune  : If True, backbone weights are trainable.

    Returns:
        tf.keras.Model compiled-ready.

    Raises:
        ValueError: if model_name is not in the registry.
    """
    if model_name not in _BACKBONE_REGISTRY:
        raise ValueError(
            f"Unknown model '{model_name}'. "
            f"Choose from: {list(_BACKBONE_REGISTRY.keys())}"
        )

    backbone_cls, _, _ = _BACKBONE_REGISTRY[model_name]
    input_shape        = _get_input_shape(model_name)

    inp      = Input(shape=input_shape, name='image_input')
    backbone = backbone_cls(include_top=False, weights='imagenet',
                            input_shape=input_shape)
    backbone.trainable = fine_tune

    x   = backbone(inp, training=fine_tune)
    x   = GlobalAveragePooling2D(name='gap')(x)
    x   = Dense(DENSE_UNITS, activation='relu', name='dense_512')(x)
    x   = BatchNormalization(name='bn')(x)
    x   = Dropout(DROPOUT, name='dropout')(x)
    out = Dense(1, activation='sigmoid', name='output')(x)

    return Model(inputs=inp, outputs=out, name=model_name)


def _get_input_shape(model_name: str):
    """Return the required input shape (H, W, 3) for a given backbone."""
    _, _, hw = _BACKBONE_REGISTRY[model_name]
    return (*hw, 3)


def preprocess_for_model(images: np.ndarray, model_name: str) -> np.ndarray:
    """
    Apply the correct preprocessing function for `model_name`.

    Note: InceptionV3 and Xception require 299×299 images. If `images`
    is (N, 224, 224, 3) these are resized via tf.image.resize before
    preprocessing.

    Args:
        images     : np.ndarray (N, H, W, 3), values in [0, 1].
        model_name : str — key in _BACKBONE_REGISTRY.

    Returns:
        np.ndarray preprocessed for the target backbone.
    """
    _, preprocess_fn, target_hw = _BACKBONE_REGISTRY[model_name]
    imgs = images * 255.0   # undo [0,1] normalisation first

    if model_name in _299_MODELS:
        imgs = tf.image.resize(imgs, target_hw).numpy()

    return preprocess_fn(imgs).astype(np.float32)


# =============================================================================
# Single-baseline K-fold training
# =============================================================================

def _evaluate(model, ds, y_true):
    """Return a dict of binary classification metrics (all × 100 = %)."""
    proba  = model.predict(ds, verbose=0).flatten()
    y_pred = (proba >= 0.5).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred).ravel()

    return {
        'accuracy'   : accuracy_score(y_true, y_pred) * 100,
        'f1'         : f1_score(y_true, y_pred, zero_division=0) * 100,
        'auc'        : roc_auc_score(y_true, proba) * 100,
        'sensitivity': recall_score(y_true, y_pred, zero_division=0) * 100,
        'specificity': (tn / (tn + fp + 1e-8)) * 100,
        'precision'  : precision_score(y_true, y_pred, zero_division=0) * 100,
    }


def _build_single_input_dataset(images, labels,
                                 augment=False, shuffle=False):
    """Build a simple (image, label) tf.data.Dataset for baseline models."""
    ds = tf.data.Dataset.from_tensor_slices((images, labels))
    if shuffle:
        ds = ds.shuffle(buffer_size=len(labels), seed=42)
    if augment:
        def _aug(img, lbl):
            if tf.random.uniform(()) > 0.5:
                img = tf.image.flip_left_right(img)
            if tf.random.uniform(()) > 0.5:
                img = tf.image.flip_up_down(img)
            delta = tf.random.uniform((), -0.1, 0.1)
            img = tf.clip_by_value(img + delta, 0.0, 1.0)
            img.set_shape(_get_input_shape('MobileNetV2'))  # overridden below
            return img, lbl
        ds = ds.map(_aug, num_parallel_calls=tf.data.AUTOTUNE)
    return ds.batch(BATCH_SIZE).prefetch(tf.data.AUTOTUNE)


def train_baseline(model_name: str, images_01: np.ndarray,
                   labels: np.ndarray, save_dir: str = '.') -> dict:
    """
    Train a single baseline model with stratified K-fold cross-validation.

    Args:
        model_name : str — one of the keys in _BACKBONE_REGISTRY.
        images_01  : np.ndarray (N, H, W, 3), values in [0, 1] (NOT
                     MobileNetV2-scaled — preprocessing is applied here).
        labels     : np.ndarray (N,) int.
        save_dir   : str — directory for checkpoints.

    Returns:
        fold_metrics : dict {metric: [fold_1_val, …, fold_N_val]}
    """
    os.makedirs(save_dir, exist_ok=True)

    # Apply backbone-specific preprocessing once (before splitting)
    images = preprocess_for_model(images_01, model_name)
    input_shape = _get_input_shape(model_name)

    print(f"\n{'=' * 65}")
    print(f"  Baseline: {model_name}  |  Input: {input_shape}")
    print(f"{'=' * 65}")

    skf = StratifiedKFold(n_splits=N_FOLDS, shuffle=True, random_state=42)

    fold_metrics = {
        'accuracy': [], 'f1': [], 'auc': [],
        'sensitivity': [], 'specificity': [], 'precision': [],
    }

    for fold, (tr_idx, val_idx) in enumerate(skf.split(images, labels), start=1):
        print(f"\n  Fold {fold}/{N_FOLDS}")

        x_tr, x_val = images[tr_idx], images[val_idx]
        y_tr, y_val = labels[tr_idx], labels[val_idx]

        class_w = compute_class_weights(y_tr)

        # Build simple single-input tf.data datasets
        train_ds = (tf.data.Dataset.from_tensor_slices((x_tr, y_tr))
                    .shuffle(len(y_tr), seed=42)
                    .batch(BATCH_SIZE).prefetch(tf.data.AUTOTUNE))
        val_ds   = (tf.data.Dataset.from_tensor_slices((x_val, y_val))
                    .batch(BATCH_SIZE).prefetch(tf.data.AUTOTUNE))

        tf.keras.backend.clear_session()
        model = build_baseline_model(model_name, fine_tune=False)
        model.compile(
            optimizer=Adam(learning_rate=LR),
            loss='binary_crossentropy',
            metrics=['accuracy', tf.keras.metrics.AUC(name='auc')],
        )

        ckpt_path = os.path.join(save_dir, f'{model_name}_fold_{fold}.keras')

        callbacks = [
            ModelCheckpoint(ckpt_path, monitor='val_auc',
                            save_best_only=True, mode='max', verbose=0),
            EarlyStopping(monitor='val_auc', patience=10,
                          restore_best_weights=True, mode='max'),
            ReduceLROnPlateau(monitor='val_loss', factor=0.5,
                              patience=5, min_lr=1e-6, verbose=0),
            TimingCallback(),
        ]

        model.fit(train_ds, validation_data=val_ds,
                  epochs=EPOCHS, callbacks=callbacks,
                  class_weight=class_w, verbose=1)

        metrics = _evaluate(model, val_ds, y_val)
        for key, val in metrics.items():
            fold_metrics[key].append(val)

        print(f"    Acc={metrics['accuracy']:.2f}%  "
              f"F1={metrics['f1']:.2f}%  "
              f"AUC={metrics['auc']:.2f}%")

    print(f"\n  {model_name} — Average across {N_FOLDS} folds:")
    for k, v in fold_metrics.items():
        print(f"    {k.capitalize():12s}: {np.mean(v):.2f}% ± {np.std(v):.2f}%")

    return fold_metrics


# =============================================================================
# Full comparison run
# =============================================================================

BASELINE_MODELS = [
    'DenseNet121',
    'MobileNetV2',
    'InceptionV3',
    'ResNet101V2',
    'Xception',
]


def run_comparison(images_01: np.ndarray, labels: np.ndarray,
                   save_dir: str = 'comparison_results') -> dict:
    """
    Train ALL baseline models and return their fold-wise metrics.

    Args:
        images_01 : np.ndarray (N, H, W, 3) in [0, 1].
                    Each baseline applies its own preprocessing internally.
        labels    : np.ndarray (N,) int.
        save_dir  : str — root output directory.

    Returns:
        all_metrics : dict {model_name: fold_metrics_dict}
    """
    os.makedirs(save_dir, exist_ok=True)
    all_metrics = {}

    for model_name in BASELINE_MODELS:
        model_dir = os.path.join(save_dir, model_name)
        all_metrics[model_name] = train_baseline(
            model_name=model_name,
            images_01=images_01,
            labels=labels,
            save_dir=model_dir,
        )

    return all_metrics


# =============================================================================
# Comparison table plot
# =============================================================================

def plot_comparison_table(sgan_metrics: dict, baseline_metrics: dict,
                          save_path: str = None):
    """
    Save a publication-style comparison table:
    Model | Accuracy | F1 | AUC | Sensitivity | Specificity | Precision

    Args:
        sgan_metrics     : fold_metrics dict from train_sgan().
        baseline_metrics : dict {model_name: fold_metrics dict}.
        save_path        : str or None — output PNG path.
    """
    metric_keys    = ['accuracy', 'f1', 'auc', 'sensitivity', 'specificity', 'precision']
    col_labels     = ['Model', 'Accuracy (%)', 'F1 (%)', 'AUC (%)',
                      'Sensitivity (%)', 'Specificity (%)', 'Precision (%)']

    def _fmt(vals):
        return f"{np.mean(vals):.2f} ± {np.std(vals):.2f}"

    rows = [['SGAN (ours)'] + [_fmt(sgan_metrics[k]) for k in metric_keys]]

    for name in BASELINE_MODELS:
        m = baseline_metrics[name]
        rows.append([name] + [_fmt(m[k]) for k in metric_keys])

    fig_h = max(2.5, 0.55 * (len(rows) + 2))
    fig, ax = plt.subplots(figsize=(18, fig_h))
    ax.axis('off')

    tbl = ax.table(cellText=rows, colLabels=col_labels,
                   cellLoc='center', loc='center')
    tbl.auto_set_font_size(False)
    tbl.set_fontsize(9)
    tbl.scale(1.0, 1.8)

    header_color = '#1A3055'
    sgan_color   = '#D6F0D6'      # light green to highlight SGAN row
    alt_colors   = ['#F4F8FF', '#FFFFFF']

    for (row, col), cell in tbl.get_celld().items():
        cell.set_edgecolor('#9AAFC6')
        cell.set_linewidth(0.6)
        if row == 0:
            cell.set_facecolor(header_color)
            cell.set_text_props(color='white', fontweight='bold')
        elif row == 1:                      # SGAN row
            cell.set_facecolor(sgan_color)
            cell.set_text_props(fontweight='bold')
        else:
            cell.set_facecolor(alt_colors[(row - 1) % 2])
            if col == 0:
                cell.set_text_props(fontweight='bold')

    plt.title(
        'Classification Performance Comparison — BUSI Dataset\n'
        'Mean ± Std across 5-Fold Cross-Validation',
        fontsize=11, fontweight='bold', pad=12,
    )
    plt.tight_layout()

    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"  Comparison table saved → {save_path}")
    plt.close()
