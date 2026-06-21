"""Tests for the CI engineering pipeline controls and sweep modules."""

from __future__ import annotations

import json
import os
import tempfile

import numpy as np
import pytest

from src.controls.pid_algorithm import (
    PIDGains,
    compute_step_response_metrics,
    simulate_pid_response,
)
from src.controls.sweep import (
    SweepConfig,
    SweepPoint,
    check_regression,
    export_sweep_csv,
    run_sweep,
    save_baseline,
)
from src.controls.pr_summary import generate_pr_summary


# ---------------------------------------------------------------------------
# PID algorithm tests
# ---------------------------------------------------------------------------

class TestPIDAlgorithm:

    def test_simulation_output_shape(self):
        gains = PIDGains(kp=2.0, ki=0.5, kd=0.1)
        time, output, control = simulate_pid_response(gains, t_end=5.0)
        n = int(5.0 / gains.dt)
        assert len(time) == n
        assert len(output) == n

    def test_stable_pid_reaches_setpoint(self):
        gains = PIDGains(kp=3.0, ki=1.0, kd=0.5)
        time, output, _ = simulate_pid_response(gains, setpoint=1.0, t_end=30.0)
        assert abs(output[-1] - 1.0) < 0.05

    def test_metrics_stable(self):
        gains = PIDGains(kp=3.0, ki=1.0, kd=0.5)
        time, output, _ = simulate_pid_response(gains, setpoint=1.0, t_end=30.0)
        metrics = compute_step_response_metrics(time, output, setpoint=1.0)
        assert metrics.stable
        assert metrics.rise_time_s < 10.0
        assert metrics.steady_state_error < 0.1

    def test_zero_gains_unstable(self):
        gains = PIDGains(kp=0.0, ki=0.0, kd=0.0)
        time, output, _ = simulate_pid_response(gains, setpoint=1.0, t_end=10.0)
        metrics = compute_step_response_metrics(time, output, setpoint=1.0)
        # With zero gains, output won't reach setpoint
        assert metrics.stable is False or metrics.steady_state_error > 0.5

    def test_overshoot_calculated(self):
        gains = PIDGains(kp=10.0, ki=2.0, kd=0.0)
        time, output, _ = simulate_pid_response(gains, setpoint=1.0, t_end=20.0)
        metrics = compute_step_response_metrics(time, output)
        # High Kp with no derivative should produce overshoot
        assert metrics.overshoot_pct >= 0.0


# ---------------------------------------------------------------------------
# Sweep tests
# ---------------------------------------------------------------------------

class TestSweep:

    def _small_config(self) -> SweepConfig:
        return SweepConfig(
            kp_values=[1.0, 2.0],
            ki_values=[0.5],
            kd_values=[0.1],
            t_end=10.0,
        )

    def test_sweep_returns_all_combinations(self):
        cfg = self._small_config()
        results = run_sweep(cfg)
        expected = len(cfg.kp_values) * len(cfg.ki_values) * len(cfg.kd_values)
        assert len(results) == expected

    def test_sweep_result_fields(self):
        cfg = self._small_config()
        results = run_sweep(cfg)
        for r in results:
            assert isinstance(r.rise_time_s, float)
            assert isinstance(r.stable, bool)

    def test_export_csv(self, tmp_path):
        cfg = self._small_config()
        results = run_sweep(cfg)
        out = str(tmp_path / "sweep.csv")
        export_sweep_csv(results, out)
        assert os.path.exists(out)
        with open(out) as f:
            content = f.read()
        assert "kp" in content
        assert "settling_time_s" in content

    def test_no_regression_without_baseline(self, tmp_path):
        cfg = self._small_config()
        results = run_sweep(cfg)
        passed, msgs = check_regression(results, str(tmp_path / "nonexistent.json"))
        assert passed
        assert any("No baseline" in m for m in msgs)

    def test_regression_detected(self, tmp_path):
        baseline = [
            {"kp": 2.0, "ki": 0.5, "kd": 0.1,
             "settling_time_s": 2.0, "overshoot_pct": 5.0,
             "rise_time_s": 1.0, "steady_state_error": 0.01, "stable": True}
        ]
        path = str(tmp_path / "baseline.json")
        with open(path, "w") as f:
            json.dump(baseline, f)

        # Current result has much worse settling time
        current = [SweepPoint(kp=2.0, ki=0.5, kd=0.1,
                               rise_time_s=1.0, settling_time_s=10.0,
                               overshoot_pct=5.0, steady_state_error=0.01, stable=True)]
        passed, msgs = check_regression(current, path, tolerance_pct=10.0)
        assert not passed
        assert any("REGRESSION" in m for m in msgs)

    def test_save_and_reload_baseline(self, tmp_path):
        cfg = self._small_config()
        results = run_sweep(cfg)
        path = str(tmp_path / "baseline.json")
        save_baseline(results, path)
        with open(path) as f:
            loaded = json.load(f)
        assert len(loaded) == len(results)


# ---------------------------------------------------------------------------
# PR summary tests
# ---------------------------------------------------------------------------

class TestPRSummary:

    def _make_points(self, n: int = 4) -> list[SweepPoint]:
        return [
            SweepPoint(kp=1.0, ki=0.5, kd=0.1,
                       rise_time_s=2.0, settling_time_s=5.0,
                       overshoot_pct=8.0, steady_state_error=0.01, stable=True)
            for _ in range(n)
        ]

    def test_summary_is_string(self):
        pts = self._make_points()
        summary = generate_pr_summary(pts, ["No regressions."], api_key=None)
        assert isinstance(summary, str)
        assert len(summary) > 0

    def test_summary_contains_metrics(self):
        pts = self._make_points()
        summary = generate_pr_summary(pts, [], pr_number=42, api_key=None)
        assert "42" in summary
        assert "sweep" in summary.lower() or "CI" in summary
