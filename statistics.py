"""
statistics.py
=============
Statistical significance testing for the SGAN project:

  - wilcoxon_significance_test() — paired Wilcoxon signed-rank tests
                                    comparing SGAN vs. baseline models
  - _plot_wilcoxon_table()       — publication-quality PNG summary table
"""

import numpy as np
import matplotlib.pyplot as plt
from scipy.stats import wilcoxon

from config import N_FOLDS


# =============================================================================
# Wilcoxon signed-rank test
# =============================================================================

def wilcoxon_significance_test(
        sgan_fold_metrics: dict,
        baseline_fold_metrics: dict,
        metrics: tuple = ('auc', 'f1'),
        alpha: float = 0.05,
        save_path: str = None,
) -> dict:
    """
    Perform paired Wilcoxon signed-rank tests comparing SGAN against every
    pre-trained baseline model on the BUSI dataset.

    Because scores are paired fold-by-fold (same splits, same seed), the
    Wilcoxon signed-rank test is the appropriate non-parametric alternative
    to a paired t-test when normality cannot be assumed.

    Args:
        sgan_fold_metrics (dict):
            Fold-wise metric lists for SGAN.
            Format: {'auc': [f1_val, …, fN_val], 'f1': […], …}
            Values are in percentage points (0–100).

        baseline_fold_metrics (dict):
            Nested dict of fold-wise metric lists for every baseline.
            Format: {'ModelName': {'auc': […], 'f1': […], …}, …}

        metrics (tuple): Metric keys to test. Default: ('auc', 'f1').
        alpha   (float): Significance threshold. Default: 0.05.
        save_path (str): If given, saves the summary table as a PNG.

    Returns:
        Nested dict keyed by model name → metric → result dict:
        {
            'sgan_mean'    : float,
            'baseline_mean': float,
            'statistic'    : float,
            'p_value'      : float,
            'significant'  : bool,
            'direction'    : str,   # 'SGAN >' | 'SGAN <' | 'tie'
        }
    """
    results = {}
    metric_labels = {m: m.upper() for m in metrics}

    print("\n" + "=" * 70)
    print("  PAIRED WILCOXON SIGNED-RANK TEST: SGAN vs. Pre-trained Baselines")
    print(f"  Dataset: BUSI | Folds: {N_FOLDS} | α = {alpha}")
    print("=" * 70)

    for model_name, base_metrics in baseline_fold_metrics.items():
        results[model_name] = {}

        for metric in metrics:
            sgan_scores = np.array(sgan_fold_metrics[metric], dtype=np.float64)
            base_scores = np.array(base_metrics[metric],      dtype=np.float64)

            if len(sgan_scores) != len(base_scores):
                raise ValueError(
                    f"Fold count mismatch for '{model_name}' / '{metric}': "
                    f"SGAN has {len(sgan_scores)} folds, "
                    f"baseline has {len(base_scores)} folds."
                )

            diffs = sgan_scores - base_scores

            # Wilcoxon requires non-zero differences
            if np.all(diffs == 0):
                stat, p_val = float('nan'), 1.0
            else:
                stat, p_val = wilcoxon(diffs, alternative='two-sided',
                                       zero_method='wilcox')

            sgan_mean = float(np.mean(sgan_scores))
            base_mean = float(np.mean(base_scores))
            direction = _get_direction(stat, sgan_mean, base_mean)

            results[model_name][metric] = {
                'sgan_mean'    : sgan_mean,
                'baseline_mean': base_mean,
                'statistic'    : float(stat),
                'p_value'      : float(p_val),
                'significant'  : bool(p_val < alpha),
                'direction'    : direction,
            }

    _print_wilcoxon_report(results, metrics, metric_labels, alpha)
    _plot_wilcoxon_table(results, metrics, metric_labels, alpha, save_path)

    return results


def _get_direction(stat, sgan_mean, base_mean):
    """Return a human-readable comparison direction string."""
    if np.isnan(stat):
        return 'tie'
    if sgan_mean > base_mean:
        return 'SGAN >'
    if sgan_mean < base_mean:
        return 'SGAN <'
    return 'tie'


def _print_wilcoxon_report(results, metrics, metric_labels, alpha):
    """Print a formatted console report of all test results."""
    for model_name, metric_results in results.items():
        print(f"\n  Model: {model_name}")
        print(f"  {'Metric':<6} | {'SGAN':>7} | {'Baseline':>9} | "
              f"{'W-stat':>8} | {'p-value':>9} | {'Sig.':>5} | Direction")
        print(f"  {'-'*6}-+-{'-'*7}-+-{'-'*9}-+-{'-'*8}-+-{'-'*9}-+-{'-'*5}-+-{'-'*12}")

        for metric in metrics:
            r   = metric_results[metric]
            sig = '✓ *' if r['significant'] else ''
            w   = f"{r['statistic']:.3f}" if not np.isnan(r['statistic']) else '—'
            print(f"  {metric_labels[metric]:<6} | "
                  f"{r['sgan_mean']:>6.2f}% | "
                  f"{r['baseline_mean']:>8.2f}% | "
                  f"{w:>8} | "
                  f"{r['p_value']:>9.4f} | "
                  f"{sig:>5} | "
                  f"{r['direction']}")

    print(f"\n  (* p < {alpha:.2f} — statistically significant)")
    print("=" * 70)


# =============================================================================
# Publication-style PNG table
# =============================================================================

def _plot_wilcoxon_table(results, metrics, metric_labels, alpha, save_path):
    """
    Render a publication-quality Wilcoxon results table and save as PNG.

    Columns: Model | Metric | SGAN Mean | Baseline Mean | W | p-value | Sig.
    Significant rows (p < alpha) are highlighted in light gold.
    """
    col_labels = [
        'Model', 'Metric',
        'SGAN Mean (%)', 'Baseline Mean (%)',
        'W Statistic', 'p-value', 'Significant',
    ]

    rows = []
    for model_name, metric_results in results.items():
        for metric in metrics:
            r       = metric_results[metric]
            sig_str = f"Yes (p={r['p_value']:.4f})" if r['significant'] else 'No'
            w_str   = f"{r['statistic']:.3f}" if not np.isnan(r['statistic']) else '—'
            rows.append([
                model_name,
                metric_labels[metric],
                f"{r['sgan_mean']:.2f}",
                f"{r['baseline_mean']:.2f}",
                w_str,
                f"{r['p_value']:.4f}",
                sig_str,
            ])

    fig_h = max(2.5, 0.55 * (len(rows) + 2))
    fig, ax = plt.subplots(figsize=(14, fig_h))
    ax.axis('off')

    tbl = ax.table(cellText=rows, colLabels=col_labels,
                   cellLoc='center', loc='center')
    tbl.auto_set_font_size(False)
    tbl.set_fontsize(9.5)
    tbl.scale(1.0, 1.7)

    header_color = '#1A3055'
    sig_color    = '#FFF3CD'         # light gold for significant rows
    alt_colors   = ['#F4F8FF', '#FFFFFF']

    for (row, col), cell in tbl.get_celld().items():
        cell.set_edgecolor('#9AAFC6')
        cell.set_linewidth(0.6)
        if row == 0:
            cell.set_facecolor(header_color)
            cell.set_text_props(color='white', fontweight='bold')
        else:
            is_sig     = rows[row - 1][6].startswith('Yes')
            face_color = sig_color if is_sig else alt_colors[(row - 1) % 2]
            cell.set_facecolor(face_color)
            if col in (0, 1, 6):
                cell.set_text_props(fontweight='bold')

    plt.title(
        f'Paired Wilcoxon Signed-Rank Test: SGAN vs. Pre-trained Baselines '
        f'(BUSI Dataset, α = {alpha})',
        fontsize=11, fontweight='bold', pad=12,
    )
    plt.tight_layout()

    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"  Wilcoxon table saved → {save_path}")
    plt.close()
