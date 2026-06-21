"""
controls/sweep.py
~~~~~~~~~~~~~~~~~
Parameter sweep engine for controls CI pipeline.

Runs a matrix of (Kp, Ki, Kd) combinations, records performance metrics,
and flags regressions against a stored baseline.
"""

from __future__ import annotations

import csv
import json
from dataclasses import asdict, dataclass
from itertools import product
from pathlib import Path
from typing import Any

from .pid_algorithm import PIDGains, StepResponse, compute_step_response_metrics, simulate_pid_response


@dataclass
class SweepPoint:
    """Single point in the parameter sweep."""

    kp: float
    ki: float
    kd: float
    rise_time_s: float
    settling_time_s: float
    overshoot_pct: float
    steady_state_error: float
    stable: bool


@dataclass
class SweepConfig:
    """Defines the parameter sweep matrix."""

    kp_values: list[float]
    ki_values: list[float]
    kd_values: list[float]
    setpoint: float = 1.0
    plant_tau: float = 2.0
    plant_gain: float = 1.0
    t_end: float = 20.0
    dt: float = 0.01


def run_sweep(config: SweepConfig) -> list[SweepPoint]:
    """
    Execute the full parameter sweep matrix.

    Returns a list of SweepPoint results, one per (Kp, Ki, Kd) combination.
    """
    results: list[SweepPoint] = []

    combinations = list(product(config.kp_values, config.ki_values, config.kd_values))
    print(f"Running sweep: {len(combinations)} combinations...")

    for kp, ki, kd in combinations:
        gains = PIDGains(kp=kp, ki=ki, kd=kd, dt=config.dt)
        time, output, _ = simulate_pid_response(
            gains,
            setpoint=config.setpoint,
            plant_tau=config.plant_tau,
            plant_gain=config.plant_gain,
            t_end=config.t_end,
        )
        metrics = compute_step_response_metrics(time, output, setpoint=config.setpoint)
        results.append(
            SweepPoint(
                kp=kp,
                ki=ki,
                kd=kd,
                rise_time_s=metrics.rise_time_s,
                settling_time_s=metrics.settling_time_s,
                overshoot_pct=metrics.overshoot_pct,
                steady_state_error=metrics.steady_state_error,
                stable=metrics.stable,
            )
        )

    return results


def export_sweep_csv(results: list[SweepPoint], path: str) -> None:
    """Write sweep results to CSV (uploaded as CI artifact)."""
    if not results:
        return
    fields = list(asdict(results[0]).keys())
    with open(path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(asdict(r) for r in results)


def check_regression(
    current: list[SweepPoint],
    baseline_path: str,
    tolerance_pct: float = 10.0,
) -> tuple[bool, list[str]]:
    """
    Compare current sweep results against a stored baseline.

    Parameters
    ----------
    current:
        Results from the current CI run.
    baseline_path:
        Path to baseline JSON file.
    tolerance_pct:
        Allowable % degradation in settling time and overshoot before regression.

    Returns
    -------
    (all_pass, messages)
    """
    baseline_file = Path(baseline_path)
    if not baseline_file.exists():
        return True, [f"No baseline found at {baseline_path} — skipping regression check."]

    with open(baseline_path) as f:
        baseline_data: list[dict[str, Any]] = json.load(f)

    # Index baseline by (kp, ki, kd)
    baseline_map = {
        (b["kp"], b["ki"], b["kd"]): b for b in baseline_data
    }

    messages: list[str] = []
    regressions = 0

    for pt in current:
        key = (pt.kp, pt.ki, pt.kd)
        if key not in baseline_map:
            continue
        base = baseline_map[key]

        for metric in ["settling_time_s", "overshoot_pct"]:
            base_val = float(base.get(metric, 0.0))
            curr_val = float(getattr(pt, metric))
            if base_val == 0.0:
                continue
            delta_pct = (curr_val - base_val) / abs(base_val) * 100.0
            if delta_pct > tolerance_pct:
                messages.append(
                    f"REGRESSION Kp={pt.kp} Ki={pt.ki} Kd={pt.kd}: "
                    f"{metric} degraded {delta_pct:.1f}% "
                    f"(baseline={base_val:.3f}, current={curr_val:.3f})"
                )
                regressions += 1

    if regressions == 0:
        messages.append(f"No regressions detected ({len(current)} points vs baseline).")

    return regressions == 0, messages


def save_baseline(results: list[SweepPoint], path: str) -> None:
    """Persist current results as the new baseline."""
    with open(path, "w") as f:
        json.dump([asdict(r) for r in results], f, indent=2)
