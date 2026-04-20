"""Plot Figure 3 from saved metrics.json files in the outputs directory.

Usage:
    python -m uvfa.scripts.plot_fig3 --output-dir outputs/fig3

Scans outputs/<output_dir>/seed_*/*/metrics.json, groups by method,
and produces the aggregate figure.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from uvfa.eval.plotting import plot_learning_curves
from uvfa.utils.io import ensure_dir


def load_history_from_json(json_path: Path) -> dict:
    """Load metrics.json and convert to history dict format.

    metrics.json is a list of per-step records like:
        [{"step": 250, "global_step": 250, "train_mse": ..., "policy_quality": ...}, ...]

    Returns a history dict with keys: steps, policy_quality, mse,
    val_seen_mse, unseen_policy_quality, val_unseen_mse.
    """
    with open(json_path) as f:
        records = json.load(f)

    history = {
        "steps": [],
        "policy_quality": [],
        "mse": [],
        "val_seen_mse": [],
        "unseen_policy_quality": [],
        "val_unseen_mse": [],
    }

    for rec in records:
        step = rec.get("global_step", rec.get("step"))
        if step is None:
            continue
        history["steps"].append(step)
        history["policy_quality"].append(rec.get("policy_quality", 0.0))
        history["mse"].append(rec.get("train_mse", 0.0))
        history["val_seen_mse"].append(rec.get("val_seen_mse", 0.0))
        history["unseen_policy_quality"].append(rec.get("unseen_policy_quality", 0.0))
        history["val_unseen_mse"].append(rec.get("val_unseen_mse", 0.0))

    return history


def main():
    parser = argparse.ArgumentParser(description="Plot Figure 3 from saved metrics")
    parser.add_argument("--output-dir", type=str, default="outputs/fig3",
                        help="Root output directory containing seed_*/method/ subdirs")
    parser.add_argument("--out", type=str, default=None,
                        help="Output figure path (default: <output-dir>/aggregate/figure3.png)")
    args = parser.parse_args()

    output_dir = Path(args.output_dir)
    if not output_dir.exists():
        print(f"Error: {output_dir} does not exist")
        return

    # Discover all seed_*/method/metrics.json
    all_results: dict[str, list[dict]] = {}

    for seed_dir in sorted(output_dir.glob("seed_*")):
        if not seed_dir.is_dir():
            continue
        for method_dir in sorted(seed_dir.iterdir()):
            if not method_dir.is_dir():
                continue
            json_path = method_dir / "metrics.json"
            if not json_path.exists():
                continue
            method = method_dir.name
            history = load_history_from_json(json_path)
            if len(history["steps"]) == 0:
                continue
            all_results.setdefault(method, []).append(history)

    if not all_results:
        print(f"No metrics.json files found under {output_dir}/seed_*/*/")
        return

    for method, seeds in all_results.items():
        print(f"  {method}: {len(seeds)} seeds")

    # Plot
    fig_path = Path(args.out) if args.out else ensure_dir(output_dir / "aggregate") / "figure3.png"
    plot_learning_curves(all_results, fig_path, title="Figure 3: UVFA Learning Curves")
    print(f"\nFigure saved to {fig_path}")


if __name__ == "__main__":
    main()
