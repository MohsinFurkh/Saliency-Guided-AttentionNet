"""
saliency.py
===========
Saliency-map generation and visualisation for the SGAN project (Section 3.1):

  - _build_grad_model()               — sub-model exposing conv feature maps
  - compute_grad_cam()                — Grad-CAM heatmap (Eq. 1 & 2)
  - compute_saliency_maps()           — S_FG / S_BG normalisation (Eq. 3 & 4)
  - apply_saliency_masks()            — I_FG / I_BG masking (Eq. 5 & 6)
  - generate_saliency_guided_inputs() — full pipeline for N images
  - visualize_saliency()              — 5-panel plot for one image
  - visualize_saliency_batch()        — stratified batch visualisation
"""

import os

import numpy as np
import tensorflow as tf
import matplotlib.pyplot as plt
from tensorflow.keras.models import Model

from config import IMG_SIZE, IMG_SHAPE


# =============================================================================
# Internal helpers
# =============================================================================

def _build_grad_model(grad_cam_model, last_conv_name):
    """Return a sub-model exposing (conv_out, predictions) simultaneously."""
    return Model(
        inputs=grad_cam_model.inputs,
        outputs=[
            grad_cam_model.get_layer(last_conv_name).output,  # A^k
            grad_cam_model.output,                             # y^c
        ]
    )


def compute_saliency_maps(cam):
    """
    Normalise a Grad-CAM heatmap into S_FG and S_BG (Eq. 3 & 4).

    S_FG = (cam − min) / (max − min + ε)    [Eq. 3]
    S_BG = 1 − S_FG                         [Eq. 4]

    Args:
        cam : np.ndarray (H, W) or (H, W, 1).

    Returns:
        s_fg, s_bg : np.ndarray same shape as `cam`, values in [0, 1].
    """
    c_min, c_max = cam.min(), cam.max()
    s_fg = (cam - c_min) / (c_max - c_min + 1e-8)
    s_bg = 1.0 - s_fg
    return s_fg, s_bg


def apply_saliency_masks(image, s_fg, s_bg):
    """
    Compute element-wise saliency-guided images (Eq. 5 & 6).

    I_FG = I ⊙ S_FG    [Eq. 5]
    I_BG = I ⊙ S_BG    [Eq. 6]

    Args:
        image : np.ndarray (H, W, 3).
        s_fg  : np.ndarray (H, W) or (H, W, 1).
        s_bg  : np.ndarray (H, W) or (H, W, 1).

    Returns:
        i_fg, i_bg : np.ndarray (H, W, 3).
    """
    # Ensure broadcastable channel dimension
    if s_fg.ndim == 2:
        s_fg = s_fg[:, :, np.newaxis]
        s_bg = s_bg[:, :, np.newaxis]
    return image * s_fg, image * s_bg


# =============================================================================
# Grad-CAM (public)
# =============================================================================

def compute_grad_cam(grad_cam_model, img_tensor, class_idx, last_conv_name):
    """
    Compute the Grad-CAM localisation map for one image (Eq. 1 & 2).

    L^c_GradCAM = ReLU( Σ_k  α^c_k · A^k )          [Eq. 2]
    α^c_k = (1/Z) Σ_i Σ_j  ∂y^c / ∂A^k_ij           [Eq. 1]

    Training  → class_idx = true label.
    Inference → class_idx = predicted label.

    Args:
        grad_cam_model : Frozen MobileNetV2 model.
        img_tensor     : tf.Tensor (1, H, W, 3).
        class_idx      : int — 0 (benign) or 1 (malignant).
        last_conv_name : str — name of the last conv layer.

    Returns:
        cam : np.ndarray (H, W, 1) — resized, unnormalised Grad-CAM map.
    """
    grad_model = _build_grad_model(grad_cam_model, last_conv_name)

    with tf.GradientTape() as tape:
        conv_out, predictions = grad_model(img_tensor)
        tape.watch(conv_out)
        class_score = (predictions[:, 0] if class_idx == 1
                       else 1.0 - predictions[:, 0])

    grads   = tape.gradient(class_score, conv_out)
    alpha_k = tf.reduce_mean(grads, axis=[1, 2], keepdims=True)
    cam     = tf.nn.relu(tf.reduce_sum(conv_out * alpha_k, axis=-1))
    cam     = tf.image.resize(cam[..., tf.newaxis], IMG_SIZE, method='bilinear')

    return cam.numpy()[0]   # (H, W, 1)


# =============================================================================
# Saliency-guided input generation
# =============================================================================

def generate_saliency_guided_inputs(grad_cam_model, last_conv_name,
                                    images, labels, is_training=True):
    """
    Generate paired I_FG / I_BG arrays for all images (Eq. 3–6).

    Args:
        grad_cam_model : Frozen MobileNetV2 used for Grad-CAM.
        last_conv_name : str — name of the last conv layer ('out_relu').
        images         : np.ndarray (N, H, W, 3).
        labels         : np.ndarray (N,) int.
        is_training    : True  → use true label for Grad-CAM.
                         False → use predicted label (inference mode).

    Returns:
        i_fg, i_bg : np.ndarray (N, H, W, 3) each.
    """
    n    = len(images)
    i_fg = np.zeros_like(images, dtype=np.float32)
    i_bg = np.zeros_like(images, dtype=np.float32)

    for idx in range(n):
        if idx % 50 == 0:
            print(f"  Saliency map generation: {idx}/{n}")

        img        = images[idx]
        img_tensor = tf.expand_dims(img, 0)

        if is_training:
            class_idx = int(labels[idx])
        else:
            pred      = grad_cam_model(img_tensor, training=False).numpy()[0, 0]
            class_idx = 1 if pred >= 0.5 else 0

        cam              = compute_grad_cam(grad_cam_model, img_tensor,
                                            class_idx, last_conv_name)
        s_fg, s_bg       = compute_saliency_maps(cam)
        i_fg[idx], i_bg[idx] = apply_saliency_masks(img, s_fg, s_bg)

    return i_fg, i_bg


# =============================================================================
# Visualisation
# =============================================================================

def visualize_saliency(grad_cam_model, last_conv_name,
                       image, label, save_path=None):
    """
    Save a 5-panel saliency visualisation for a single image.

    Panels: Original | S_FG | S_BG | I_FG | I_BG

    Args:
        grad_cam_model : Frozen Grad-CAM model.
        last_conv_name : str — last conv layer name.
        image          : np.ndarray (H, W, 3).
        label          : int — 0 (benign) or 1 (malignant).
        save_path      : str or None — output PNG path.
    """
    img_tensor = tf.expand_dims(image, 0)
    cam        = compute_grad_cam(grad_cam_model, img_tensor,
                                  int(label), last_conv_name)
    s_fg, s_bg = compute_saliency_maps(cam)
    i_fg, i_bg = apply_saliency_masks(image, s_fg, s_bg)

    panels = [image, s_fg.squeeze(), s_bg.squeeze(), i_fg, i_bg]
    titles = ['Original I', 'S_FG (Eq.3)', 'S_BG (Eq.4)',
              'I_FG (Eq.5)', 'I_BG (Eq.6)']
    cmaps  = ['gray', 'jet', 'jet_r', 'gray', 'gray']

    fig, axes = plt.subplots(1, 5, figsize=(22, 4))
    for ax, panel, title, cmap in zip(axes, panels, titles, cmaps):
        ax.imshow(np.clip(panel, 0, 1), cmap=cmap)
        ax.set_title(title, fontsize=11)
        ax.axis('off')

    cls_str = 'Malignant' if label == 1 else 'Benign'
    plt.suptitle(f'SGAN Saliency Maps  |  True label: {cls_str}',
                 fontsize=13, fontweight='bold')
    plt.tight_layout()

    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"  Saved → {save_path}")
    plt.close()


def visualize_saliency_batch(grad_cam_model, last_conv_name,
                             images, labels, n_samples=10, save_dir='.'):
    """
    Save saliency visualisations for `n_samples` stratified random images.

    Sampling is balanced (~half benign, ~half malignant).
    Output files: saliency_example_1.png … saliency_example_<n>.png

    Args:
        grad_cam_model : Frozen Grad-CAM model.
        last_conv_name : str — last conv layer name.
        images         : np.ndarray (N, H, W, 3).
        labels         : np.ndarray (N,) int.
        n_samples      : int — total number of images to visualise.
        save_dir       : str — output directory.
    """
    rng = np.random.default_rng(seed=0)

    benign_idx    = np.where(labels == 0)[0]
    malignant_idx = np.where(labels == 1)[0]

    n_mal = n_samples // 2
    n_ben = n_samples - n_mal

    chosen = np.concatenate([
        rng.choice(benign_idx,    size=min(n_ben, len(benign_idx)),    replace=False),
        rng.choice(malignant_idx, size=min(n_mal, len(malignant_idx)), replace=False),
    ])
    rng.shuffle(chosen)

    print(f"\nGenerating {len(chosen)} saliency visualisations...")
    for k, idx in enumerate(chosen, start=1):
        save_path = os.path.join(save_dir, f'saliency_example_{k}.png')
        visualize_saliency(grad_cam_model, last_conv_name,
                           images[idx], labels[idx],
                           save_path=save_path)

    print(f"  All saliency images saved to: {save_dir}")
