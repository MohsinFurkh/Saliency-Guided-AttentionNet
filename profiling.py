"""
profiling.py
============
Model profiling utilities for the SGAN project:

  - get_flops()              — estimate GFLOPs via TF graph profiler
  - _run_full_pipeline()     — single end-to-end inference pass (helper)
  - measure_inference_time() — timed 4-stage pipeline benchmark
  - plot_summary_table()     — save publication-style profile table as PNG

Inference Time Definition
-------------------------
True end-to-end latency covers four sequential stages per image:

    Stage 1  T_Base_Forward     : MobileNetV2 forward → predicted label
    Stage 2  T_GradCAM_Backward : GradientTape backward → CAM weights
    Stage 3  T_Saliency_Ops     : normalise, compute I_FG / I_BG  (Eq. 3–6)
    Stage 4  T_SGAN_Forward     : dual-branch SGAN forward → sigmoid output

    T_Total = Stage1 + Stage2 + Stage3 + Stage4

Timing only Stage 4 (as naïve implementations do) severely under-reports
true latency because the GradientTape backward pass dominates (~2–3× a
single forward pass).
"""

import time

import numpy as np
import tensorflow as tf
import matplotlib.pyplot as plt
from tensorflow.keras.models import Model

from config import IMG_SIZE


# =============================================================================
# GFLOPs estimation
# =============================================================================

def get_flops(model, input_shapes=None):
    """
    Estimate GFLOPs for a Keras model using TensorFlow's graph profiler.

    For SGAN's dual-input signature pass:
        input_shapes = [(1, 224, 224, 3), (1, 224, 224, 3)]

    Args:
        model        : tf.keras.Model to profile.
        input_shapes : list of per-input shapes including batch dim.
                       Defaults to batch-size-1 from model.inputs.

    Returns:
        float — GFLOPs for one forward pass.
    """
    from tensorflow.python.framework.convert_to_constants import (
        convert_variables_to_constants_v2,
    )

    if input_shapes is None:
        input_shapes = [(1, *inp.shape[1:]) for inp in model.inputs]

    specs = [tf.TensorSpec(shape, tf.float32) for shape in input_shapes]

    @tf.function
    def _fn(*args):
        return model(list(args), training=False)

    concrete  = _fn.get_concrete_function(*specs)
    frozen    = convert_variables_to_constants_v2(concrete)
    graph_def = frozen.graph.as_graph_def()

    with tf.Graph().as_default() as graph:
        tf.graph_util.import_graph_def(graph_def, name='')
        run_meta = tf.compat.v1.RunMetadata()
        opts     = tf.compat.v1.profiler.ProfileOptionBuilder.float_operation()
        prof     = tf.compat.v1.profiler.profile(
            graph=graph, run_meta=run_meta, cmd='op', options=opts
        )
        total_ops = prof.total_float_ops

    # total_float_ops counts MACs as 2 FLOPs → divide by 2 → true FLOPs
    return total_ops / 2 / 1e9


# =============================================================================
# Inference-time helpers
# =============================================================================

def _run_full_pipeline(img, img_single, grad_cam_model, grad_model, sgan_model):
    """
    Execute one complete end-to-end inference pass and return per-stage timings.

    Args:
        img            : np.ndarray (1, H, W, 3) — batched single image.
        img_single     : np.ndarray (H, W, 3)   — un-batched image.
        grad_cam_model : Frozen MobileNetV2 model.
        grad_model     : Sub-model exposing (conv_out, predictions).
        sgan_model     : Compiled SGAN model.

    Returns:
        t_base, t_gcam, t_sal, t_sgan : float milliseconds for each stage.
    """
    # Stage 1 — Base forward pass → predicted label
    t0        = time.perf_counter()
    pred      = grad_cam_model(img, training=False).numpy()[0, 0]
    class_idx = 1 if pred >= 0.5 else 0
    t_base    = (time.perf_counter() - t0) * 1000.0

    # Stage 2 — Grad-CAM backward pass (Eq. 1 & 2)
    t0 = time.perf_counter()
    with tf.GradientTape() as tape:
        conv_out, predictions = grad_model(img)
        tape.watch(conv_out)
        class_score = (predictions[:, 0] if class_idx == 1
                       else 1.0 - predictions[:, 0])
    grads   = tape.gradient(class_score, conv_out)
    alpha_k = tf.reduce_mean(grads, axis=[1, 2], keepdims=True)
    cam     = tf.nn.relu(tf.reduce_sum(conv_out * alpha_k, axis=-1))
    cam     = tf.image.resize(cam[..., tf.newaxis], IMG_SIZE).numpy()[0, :, :, 0]
    t_gcam  = (time.perf_counter() - t0) * 1000.0

    # Stage 3 — Saliency map ops (Eq. 3–6)
    t0    = time.perf_counter()
    c_min, c_max = cam.min(), cam.max()
    s_fg  = (cam - c_min) / (c_max - c_min + 1e-8)
    s_bg  = 1.0 - s_fg
    i_fg  = (img_single * s_fg[:, :, np.newaxis])[np.newaxis]
    i_bg  = (img_single * s_bg[:, :, np.newaxis])[np.newaxis]
    t_sal = (time.perf_counter() - t0) * 1000.0

    # Stage 4 — SGAN forward pass
    t0     = time.perf_counter()
    sgan_model.predict({'fg_input': i_fg, 'bg_input': i_bg}, verbose=0)
    t_sgan = (time.perf_counter() - t0) * 1000.0

    return t_base, t_gcam, t_sal, t_sgan


# =============================================================================
# Main benchmark function
# =============================================================================

def measure_inference_time(sgan_model, grad_cam_model, last_conv_name,
                           raw_images, n_runs=50):
    """
    Measure TRUE end-to-end per-image inference latency (milliseconds).

    Args:
        sgan_model     : Compiled SGAN model.
        grad_cam_model : Frozen Grad-CAM MobileNetV2 model.
        last_conv_name : str — last conv layer name ('out_relu').
        raw_images     : np.ndarray (N, H, W, 3) — raw preprocessed images
                         (NOT pre-computed saliency inputs).
        n_runs         : int — number of timed passes (default 50).

    Returns:
        dict with keys:
            total_mean_ms, total_std_ms,
            base_forward_mean_ms, grad_cam_backward_mean_ms,
            saliency_ops_mean_ms, sgan_forward_mean_ms
    """
    grad_model = Model(
        inputs=grad_cam_model.inputs,
        outputs=[grad_cam_model.get_layer(last_conv_name).output,
                 grad_cam_model.output]
    )

    img        = raw_images[[0]]   # (1, H, W, 3)
    img_single = raw_images[0]     # (H, W, 3)

    # Warm-up: 5 untimed passes
    print("  Warming up (5 passes)...")
    for _ in range(5):
        _run_full_pipeline(img, img_single, grad_cam_model, grad_model, sgan_model)

    # Timed runs
    t_base_list, t_gcam_list, t_sal_list, t_sgan_list = [], [], [], []

    for _ in range(n_runs):
        tb, tg, ts, tsgan = _run_full_pipeline(
            img, img_single, grad_cam_model, grad_model, sgan_model
        )
        t_base_list.append(tb)
        t_gcam_list.append(tg)
        t_sal_list.append(ts)
        t_sgan_list.append(tsgan)

    totals = (np.array(t_base_list) + np.array(t_gcam_list)
              + np.array(t_sal_list) + np.array(t_sgan_list))

    results = {
        'total_mean_ms'             : float(np.mean(totals)),
        'total_std_ms'              : float(np.std(totals)),
        'base_forward_mean_ms'      : float(np.mean(t_base_list)),
        'grad_cam_backward_mean_ms' : float(np.mean(t_gcam_list)),
        'saliency_ops_mean_ms'      : float(np.mean(t_sal_list)),
        'sgan_forward_mean_ms'      : float(np.mean(t_sgan_list)),
    }

    print("\nEnd-to-End Inference Time Breakdown:")
    print(f"  T_Base_Forward       : {results['base_forward_mean_ms']:.2f} ms")
    print(f"  T_GradCAM_Backward   : {results['grad_cam_backward_mean_ms']:.2f} ms")
    print(f"  T_Saliency_Ops       : {results['saliency_ops_mean_ms']:.2f} ms")
    print(f"  T_SGAN_Forward       : {results['sgan_forward_mean_ms']:.2f} ms")
    print(f"  {'─' * 35}")
    print(f"  T_Total              : "
          f"{results['total_mean_ms']:.2f} ± {results['total_std_ms']:.2f} ms")

    return results


# =============================================================================
# Summary table
# =============================================================================

def plot_summary_table(param_count, gflops,
                       training_times_per_fold, inf_results,
                       save_path=None):
    """
    Render and save a publication-style model-profile table as PNG.

    Args:
        param_count             : int   — total model parameters.
        gflops                  : float — GFLOPs for one forward pass.
        training_times_per_fold : list  — wall-clock seconds per fold.
        inf_results             : dict  — output of measure_inference_time().
        save_path               : str or None — where to save the figure.
    """
    avg_min = np.mean(training_times_per_fold) / 60.0
    std_min = np.std(training_times_per_fold)  / 60.0

    rows = [
        ['Parameters (M)',          f"{param_count / 1e6:.2f} M"],
        ['GFLOPs',                  f"{gflops:.3f}"],
        ['Training Time (avg/fold)',f"{avg_min:.2f} ± {std_min:.2f} min"],
        ['T_Base_Forward (ms)',     f"{inf_results['base_forward_mean_ms']:.2f}"],
        ['T_GradCAM_Backward (ms)',f"{inf_results['grad_cam_backward_mean_ms']:.2f}"],
        ['T_Saliency_Ops (ms)',    f"{inf_results['saliency_ops_mean_ms']:.2f}"],
        ['T_SGAN_Forward (ms)',    f"{inf_results['sgan_forward_mean_ms']:.2f}"],
        ['T_Total Inference (ms)', f"{inf_results['total_mean_ms']:.2f} "
                                   f"± {inf_results['total_std_ms']:.2f}"],
    ]

    fig, ax = plt.subplots(figsize=(9, 4.4))
    ax.axis('off')

    tbl = ax.table(cellText=rows, colLabels=['Metric', 'Value'],
                   cellLoc='center', loc='center')
    tbl.auto_set_font_size(False)
    tbl.set_fontsize(11)
    tbl.scale(1.4, 2.0)

    header_color  = '#2C3E7A'
    row_colors    = ['#F0F4FF', '#FFFFFF']
    highlight_row = len(rows)   # T_Total is the last data row

    for (row, col), cell in tbl.get_celld().items():
        cell.set_edgecolor('#AAAACC')
        cell.set_linewidth(0.8)
        if row == 0:
            cell.set_facecolor(header_color)
            cell.set_text_props(color='white', fontweight='bold')
        elif row == highlight_row:
            cell.set_facecolor('#D6E4FF')
            cell.set_text_props(fontweight='bold')
        else:
            cell.set_facecolor(row_colors[(row - 1) % 2])
            if col == 0:
                cell.set_text_props(fontweight='bold')

    plt.title('SGAN — Model Profile & End-to-End Inference Breakdown',
              fontsize=12, fontweight='bold', pad=14)
    plt.tight_layout()

    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"  Table saved → {save_path}")
    plt.close()
