#!/usr/bin/env python3
"""
run_sweep.py
~~~~~~~~~~~~
CI parameter sweep runner. Intended to be called directly by GitHub Actions.

Usage
-----
    python run_sweep.py
    python run_sweep.py --baseline baselines/baseline.json
    python run_sweep.py --save-baseline --baseline baselines/baseline.json
    python run_sweep.py --pr-number 42 --llm-summary
"""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")   # Non-interactive backend for CI
import matplotlib.pyplot as plt
import numpy as np

from src.controls.pid_algorithm import PIDGains, compute_step_response_metrics, simulate_pid_response
from src.controls.sweep import SweepConfig, check_regression, export_sweep_csv, run_sweep, save_baseline
from src.controls.pr_summary import generate_pr_summary


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="CI Engineering Parameter Sweep")
    p.add_argument("--baseline", default="baselines/baseline.json")
    p.add_argument("--save-baseline", action="store_true")
    p.add_argument("--output-dir", default="sweep_output")
    p.add_argument("--pr-number", type=int, default=None)
    p.add_argument("--llm-summary", action="store_true")
    return p.parse_args()


def main() -> int:
    args = parse_args()
    os.makedirs(args.output_dir, exist_ok=True)

    # Define sweep matrix (small enough for CI speed, large enough to be interesting)
    config = SweepConfig(
        kp_values=[0.5, 1.0, 2.0, 4.0],
        ki_values=[0.1, 0.5, 1.0],
        kd_values=[0.0, 0.1, 0.5],
        t_end=20.0,
        dt=0.01,
    )

    results = run_sweep(config)

    # Export CSV artifact
    csv_path = os.path.join(args.output_dir, "sweep_results.csv")
    export_sweep_csv(results, csv_path)
    print(f"Sweep CSV saved to {csv_path}")

    # Regression check
    passed, messages = check_regression(results, args.baseline)
    for m in messages:
        print(m)

    # Save baseline if requested
    if args.save_baseline:
        Path(args.baseline).parent.mkdir(parents=True, exist_ok=True)
        save_baseline(results, args.baseline)
        print(f"Baseline saved to {args.baseline}")

    # Generate plots
    _plot_sweep(results, args.output_dir, config)

    # PR summary
    if args.llm_summary or args.pr_number:
        summary = generate_pr_summary(results, messages, pr_number=args.pr_number)
        summary_path = os.path.join(args.output_dir, "pr_summary.md")
        with open(summary_path, "w") as f:
            f.write(summary)
        print(f"\nPR summary saved to {summary_path}")
        print("\n" + summary)

    print(f"\nSweep complete: {sum(r.stable for r in results)}/{len(results)} stable configs.")
    return 0 if passed else 1


def _plot_sweep(results, output_dir: str, config: SweepConfig) -> None:
    """Generate a stability map heatmap for the first Kd value."""
    kd_fixed = config.kd_values[0]
    filtered = [r for r in results if r.kd == kd_fixed]
    if not filtered:
        return

    kp_vals = sorted(set(r.kp for r in filtered))
    ki_vals = sorted(set(r.ki for r in filtered))
    settle_grid = np.full((len(ki_vals), len(kp_vals)), np.nan)
    stable_grid = np.zeros((len(ki_vals), len(kp_vals)), dtype=bool)

    kp_idx = {v: i for i, v in enumerate(kp_vals)}
    ki_idx = {v: i for i, v in enumerate(ki_vals)}

    for r in filtered:
        i = ki_idx[r.ki]
        j = kp_idx[r.kp]
        if r.stable and r.settling_time_s < 1e6:
            settle_grid[i, j] = r.settling_time_s
        stable_grid[i, j] = r.stable

    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    fig.suptitle(f"Parameter Sweep — Kd={kd_fixed}", fontsize=13, fontweight="bold")

    # Settling time heatmap
    ax = axes[0]
    masked = np.ma.masked_invalid(settle_grid)
    im = ax.imshow(masked, aspect="auto", cmap="RdYlGn_r",
                   extent=[min(kp_vals)-0.25, max(kp_vals)+0.25,
                           min(ki_vals)-0.05, max(ki_vals)+0.05])
    plt.colorbar(im, ax=ax, label="Settling Time [s]")
    ax.set_xlabel("Kp")
    ax.set_ylabel("Ki")
    ax.set_title("Settling Time")

    # Stability map
    ax = axes[1]
    ax.imshow(stable_grid.astype(float), aspect="auto", cmap="RdYlGn",
              extent=[min(kp_vals)-0.25, max(kp_vals)+0.25,
                      min(ki_vals)-0.05, max(ki_vals)+0.05])
    ax.set_xlabel("Kp")
    ax.set_ylabel("Ki")
    ax.set_title("Stability (green=stable)")

    plt.tight_layout()
    path = os.path.join(output_dir, "sweep_heatmap.png")
    plt.savefig(path, dpi=150)
    print(f"Heatmap saved to {path}")
    plt.close()


if __name__ == "__main__":
    sys.exit(main())
