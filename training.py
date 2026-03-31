"""
training.py
===========
SGAN training pipeline with stratified K-fold cross-validation (Section 3.5.2):

  - _evaluate_fold()   — compute all metrics from a trained model + dataset
  - _plot_history()    — save loss/AUC training curves for one fold
  - train_sgan()       — full cross-validation loop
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
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.callbacks import (
    EarlyStopping, ReduceLROnPlateau, ModelCheckpoint,
)

from config import N_FOLDS, EPOCHS, LR
from callbacks import TimingCallback
from models import build_sgan_model
from saliency import generate_saliency_guided_inputs
from models import build_grad_cam_model
from data import compute_class_weights, build_tf_dataset


# =============================================================================
# Per-fold evaluation
# =============================================================================

def _evaluate_fold(model, val_ds, y_val):
    """
    Run inference on `val_ds` and compute binary classification metrics.

    Returns:
        dict with keys: accuracy, f1, auc, sensitivity, specificity, precision
        (all values in percentage points 0–100).
    """
    proba  = model.predict(val_ds, verbose=0).flatten()
    y_pred = (proba >= 0.5).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_val, y_pred).ravel()

    return {
        'accuracy'   : accuracy_score(y_val, y_pred) * 100,
        'f1'         : f1_score(y_val, y_pred, zero_division=0) * 100,
        'auc'        : roc_auc_score(y_val, proba) * 100,
        'sensitivity': recall_score(y_val, y_pred, zero_division=0) * 100,
        'specificity': (tn / (tn + fp + 1e-8)) * 100,
        'precision'  : precision_score(y_val, y_pred, zero_division=0) * 100,
    }


# =============================================================================
# Training-curve plot
# =============================================================================

def _plot_history(history, fold, save_dir):
    """Save loss and AUC training/validation curves for a single fold."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4))

    ax1.plot(history.history['loss'],     label='Train')
    ax1.plot(history.history['val_loss'], label='Val')
    ax1.set_title(f'Binary Cross-Entropy — Fold {fold}')
    ax1.set_xlabel('Epoch')
    ax1.set_ylabel('Loss')
    ax1.legend()
    ax1.grid(alpha=0.3)

    ax2.plot(history.history['auc'],     label='Train')
    ax2.plot(history.history['val_auc'], label='Val')
    ax2.set_title(f'AUC — Fold {fold}')
    ax2.set_xlabel('Epoch')
    ax2.set_ylabel('AUC')
    ax2.legend()
    ax2.grid(alpha=0.3)

    plt.tight_layout()
    plt.savefig(os.path.join(save_dir, f'history_fold_{fold}.png'),
                dpi=300, bbox_inches='tight')
    plt.close()


# =============================================================================
# Main training function
# =============================================================================

def train_sgan(images, labels, save_dir='sgan_results'):
    """
    Full SGAN training pipeline with stratified K-fold cross-validation.

    Steps:
        1. Build a frozen Grad-CAM model.
        2. Pre-compute saliency-guided inputs (I_FG, I_BG) for all images.
        3. Run K-fold cross-validation; save best checkpoint per fold.
        4. Evaluate and aggregate metrics across folds.

    Args:
        images   : np.ndarray (N, H, W, 3) — MobileNetV2-preprocessed images.
        labels   : np.ndarray (N,) int.
        save_dir : str — directory for checkpoints and plots.

    Returns:
        fold_metrics        : dict {metric_name: [fold_1_value, …]}
        fold_training_times : list of wall-clock seconds per fold.
    """
    os.makedirs(save_dir, exist_ok=True)

    # Step 1 — Grad-CAM model
    print("=" * 65)
    print("Step 1: Building frozen Grad-CAM model (pretrained MobileNetV2)")
    grad_cam_model, last_conv = build_grad_cam_model()

    # Step 2 — Pre-compute saliency inputs
    print("\nStep 2: Pre-computing saliency-guided inputs for all images...")
    all_fg, all_bg = generate_saliency_guided_inputs(
        grad_cam_model, last_conv, images, labels, is_training=True
    )
    print(f"  I_FG shape: {all_fg.shape}  |  I_BG shape: {all_bg.shape}")

    # Step 3 — K-fold cross-validation
    print(f"\nStep 3: Starting {N_FOLDS}-fold cross-validation...")
    skf = StratifiedKFold(n_splits=N_FOLDS, shuffle=True, random_state=42)

    fold_metrics = {
        'accuracy': [], 'f1': [], 'auc': [],
        'sensitivity': [], 'specificity': [], 'precision': [],
    }
    fold_training_times = []

    for fold, (tr_idx, val_idx) in enumerate(skf.split(images, labels), start=1):
        print(f"\n{'=' * 65}")
        print(f"  FOLD {fold} / {N_FOLDS}")
        print(f"{'=' * 65}")

        fg_tr, fg_val = all_fg[tr_idx], all_fg[val_idx]
        bg_tr, bg_val = all_bg[tr_idx], all_bg[val_idx]
        y_tr,  y_val  = labels[tr_idx],  labels[val_idx]

        print(f"  Train: {len(y_tr)}  (B={(y_tr==0).sum()} M={(y_tr==1).sum()})")
        print(f"  Val  : {len(y_val)} (B={(y_val==0).sum()} M={(y_val==1).sum()})")

        class_w = compute_class_weights(y_tr)
        print(f"  Class weights: {class_w}")

        train_ds = build_tf_dataset(fg_tr, bg_tr, y_tr, augment=True,  shuffle=True)
        val_ds   = build_tf_dataset(fg_val, bg_val, y_val, augment=False, shuffle=False)

        tf.keras.backend.clear_session()
        model = build_sgan_model(fine_tune_backbone=False)
        model.compile(
            optimizer=Adam(learning_rate=LR),
            loss='binary_crossentropy',
            metrics=['accuracy', tf.keras.metrics.AUC(name='auc')],
        )

        ckpt_path = os.path.join(save_dir, f'sgan_fold_{fold}.keras')
        timing_cb = TimingCallback()

        callbacks = [
            ModelCheckpoint(ckpt_path, monitor='val_auc',
                            save_best_only=True, mode='max', verbose=0),
            EarlyStopping(monitor='val_auc', patience=10,
                          restore_best_weights=True, mode='max'),
            ReduceLROnPlateau(monitor='val_loss', factor=0.5,
                              patience=5, min_lr=1e-6, verbose=0),
            timing_cb,
        ]

        history = model.fit(
            train_ds,
            validation_data=val_ds,
            epochs=EPOCHS,
            callbacks=callbacks,
            class_weight=class_w,
            verbose=1,
        )

        fold_training_times.append(timing_cb.total_time)
        print(f"  Training wall time: {timing_cb.total_time / 60:.2f} min")

        # Evaluate
        metrics = _evaluate_fold(model, val_ds, y_val)
        for key, val in metrics.items():
            fold_metrics[key].append(val)

        print(f"\n  Fold {fold} Results:")
        for name, val in metrics.items():
            print(f"    {name.capitalize():12s}: {val:.2f}%")

        _plot_history(history, fold, save_dir)

    # Summary
    print(f"\n{'=' * 65}")
    print("AVERAGE RESULTS ACROSS ALL FOLDS")
    print(f"{'=' * 65}")
    for metric, vals in fold_metrics.items():
        print(f"  {metric.capitalize():12s}: "
              f"{np.mean(vals):.2f}% ± {np.std(vals):.2f}%")

    return fold_metrics, fold_training_times
