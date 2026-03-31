"""
main.py
=======
Entry point for the full SGAN pipeline on the BUSI dataset.

Expected directory layout:
    <DATA_DIR>/
        benign/      ← PNG/JPG/BMP benign BUS images
        malignant/   ← PNG/JPG/BMP malignant BUS images

Pipeline steps:
    1.  Load & preprocess the BUSI dataset
    2.  Train SGAN (K-fold cross-validation)
    3.  Profile SGAN  (parameter count + GFLOPs)
    4.  Measure end-to-end inference time (all 4 stages)
    5.  Save model-profile summary table
    6.  Generate saliency visualisations (10 stratified samples)
    7.  Train all baselines (DenseNet121, MobileNetV2, InceptionV3,
                             ResNet101V2, Xception)
    8.  Save comparison performance table
    9.  Run paired Wilcoxon significance tests (SGAN vs. baselines)
"""

import os

import matplotlib
matplotlib.use('Agg')   # non-interactive backend — must be set before pyplot

from config import DATA_DIR, SGAN_SAVE_DIR, COMPARE_SAVE_DIR, IMG_SHAPE
from data        import load_dataset
from models      import build_sgan_model, build_grad_cam_model
from training    import train_sgan
from profiling   import get_flops, measure_inference_time, plot_summary_table
from saliency    import visualize_saliency_batch
from comparison  import run_comparison, plot_comparison_table
from statistics  import wilcoxon_significance_test


# =============================================================================
# Helper
# =============================================================================

def _section(title: str):
    print("\n" + "=" * 65)
    print(f"  {title}")
    print("=" * 65)


# =============================================================================
# Main
# =============================================================================

def main():
    os.makedirs(SGAN_SAVE_DIR,    exist_ok=True)
    os.makedirs(COMPARE_SAVE_DIR, exist_ok=True)

    # ── 1. Load dataset ───────────────────────────────────────────────────
    _section("Step 1: Loading & preprocessing dataset")
    images_01, labels = load_dataset(DATA_DIR)  # values in [0, 1]

    # MobileNetV2-scaled copy used by SGAN training
    from data import preprocess_dataset
    images_scaled = preprocess_dataset(images_01)   # [-1, 1]

    # ── 2. Train SGAN ─────────────────────────────────────────────────────
    _section("Step 2: Training SGAN with K-fold cross-validation")
    sgan_metrics, fold_training_times = train_sgan(
        images_scaled, labels, save_dir=SGAN_SAVE_DIR
    )

    # ── 3. Profile SGAN ───────────────────────────────────────────────────
    _section("Step 3: Profiling SGAN model")
    profile_model = build_sgan_model()
    profile_model.summary()

    param_count = profile_model.count_params()
    print(f"\n  Total parameters: {param_count:,}")

    print("\n  Computing GFLOPs...")
    try:
        gflops = get_flops(profile_model,
                           input_shapes=[(1, *IMG_SHAPE), (1, *IMG_SHAPE)])
        print(f"  GFLOPs (single SGAN forward pass): {gflops:.3f}")
    except Exception as exc:
        print(f"  GFLOPs computation failed: {exc}")
        gflops = float('nan')

    # ── 4. End-to-end inference timing ───────────────────────────────────
    _section("Step 4: Measuring end-to-end inference time (all 4 stages)")
    gc_model, last_conv = build_grad_cam_model()
    inf_results = measure_inference_time(
        sgan_model     = profile_model,
        grad_cam_model = gc_model,
        last_conv_name = last_conv,
        raw_images     = images_scaled,   # raw preprocessed — NOT saliency inputs
        n_runs         = 50,
    )

    # ── 5. Model-profile table ────────────────────────────────────────────
    _section("Step 5: Saving model-profile summary table")
    plot_summary_table(
        param_count             = param_count,
        gflops                  = gflops,
        training_times_per_fold = fold_training_times,
        inf_results             = inf_results,
        save_path               = os.path.join(SGAN_SAVE_DIR,
                                               'model_profile_table.png'),
    )

    # ── 6. Saliency visualisations ────────────────────────────────────────
    _section("Step 6: Generating saliency visualisations (10 samples)")
    visualize_saliency_batch(
        grad_cam_model = gc_model,
        last_conv_name = last_conv,
        images         = images_scaled,
        labels         = labels,
        n_samples      = 10,
        save_dir       = SGAN_SAVE_DIR,
    )

    # ── 7. Train baselines ────────────────────────────────────────────────
    # Pass images_01 (raw [0,1]) — each baseline applies its own preprocessing
    _section("Step 7: Training baseline models for comparison")
    baseline_metrics = run_comparison(
        images_01 = images_01,
        labels    = labels,
        save_dir  = COMPARE_SAVE_DIR,
    )

    # ── 8. Comparison table ───────────────────────────────────────────────
    _section("Step 8: Saving performance comparison table")
    plot_comparison_table(
        sgan_metrics     = sgan_metrics,
        baseline_metrics = baseline_metrics,
        save_path        = os.path.join(COMPARE_SAVE_DIR,
                                        'comparison_table.png'),
    )

    # ── 9. Wilcoxon significance tests ────────────────────────────────────
    _section("Step 9: Paired Wilcoxon significance tests (SGAN vs. baselines)")
    wilcoxon_significance_test(
        sgan_fold_metrics     = sgan_metrics,
        baseline_fold_metrics = baseline_metrics,
        metrics               = ('auc', 'f1'),
        alpha                 = 0.05,
        save_path             = os.path.join(COMPARE_SAVE_DIR,
                                             'wilcoxon_table.png'),
    )

    _section("Pipeline complete")
    print(f"  SGAN results   → {SGAN_SAVE_DIR}")
    print(f"  Comparison     → {COMPARE_SAVE_DIR}")


if __name__ == '__main__':
    main()
