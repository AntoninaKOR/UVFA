"""Plotting utilities for figures."""

from __future__ import annotations

import os
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


def plot_learning_curves(
    results: dict[str, list[dict]],
    output_path: str | Path,
    title: str = "Learning Curves",
) -> None:
    """Plot policy quality and MSE learning curves across seeds.

    Produces a 2x3 grid:
      Row 0: Policy Quality (seen goals, unseen goals)
      Row 1: MSE            (train, val_seen, val_unseen)

    Args:
        results: dict mapping method_name -> list of per-seed metric dicts.
            Each dict has 'steps', 'policy_quality', 'mse', and
            optionally 'unseen_policy_quality', 'val_seen_mse',
            'val_unseen_mse'.
        output_path: path to save the figure
    """
    # Determine if val metrics exist
    has_val = any(
        "unseen_policy_quality" in sr
        for seed_list in results.values()
        for sr in seed_list
    )
    n_cols = 3 if has_val else 1
    fig, axes = plt.subplots(2, n_cols, figsize=(7 * n_cols, 10), squeeze=False)

    colors = {"e2e_dot": "tab:blue", "e2e_concat": "tab:orange",
              "2stage_dot": "tab:green", "direct_bootstrap": "tab:red"}

    metric_specs = [
        # (row, col, history_key, ylabel, title_suffix)
        (0, 0, "policy_quality", "Policy Quality", "All Goals"),
        (1, 0, "mse", "MSE", "Train"),
    ]
    if has_val:
        metric_specs += [
            (0, 1, "unseen_policy_quality", "Policy Quality", "Unseen Goals"),
            (1, 1, "val_seen_mse", "MSE", "Val Seen Goals"),
            (1, 2, "val_unseen_mse", "MSE", "Val Unseen Goals"),
        ]

    for method_name, seed_results in results.items():
        color = colors.get(method_name, None)
        all_steps = None

        # Collect per-metric arrays
        arrays: dict[str, list[np.ndarray]] = {}
        for sr in seed_results:
            steps = np.array(sr["steps"])
            if all_steps is None:
                all_steps = steps
            for _, _, key, _, _ in metric_specs:
                if key in sr:
                    arrays.setdefault(key, []).append(np.array(sr[key]))

        for row, col, key, ylabel, subtitle in metric_specs:
            ax = axes[row, col]
            if key not in arrays or len(arrays[key]) == 0:
                continue
            data = np.array(arrays[key])
            median = np.median(data, axis=0)
            lo = np.min(data, axis=0)
            hi = np.max(data, axis=0)
            ax.plot(all_steps, median, label=method_name, color=color)
            ax.fill_between(all_steps, lo, hi, alpha=0.2, color=color)
            ax.set_xlabel("Training Steps")
            ax.set_ylabel(ylabel)
            ax.set_title(f"{ylabel} — {subtitle}")
            ax.legend()
            ax.grid(True, alpha=0.3)

    # Hide unused cells
    used_cells = {(row, col) for row, col, *_ in metric_specs}
    for r in range(axes.shape[0]):
        for c in range(axes.shape[1]):
            if (r, c) not in used_cells:
                axes[r, c].set_visible(False)

    fig.suptitle(title, fontsize=14)
    plt.tight_layout()
    Path(output_path).parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(output_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
