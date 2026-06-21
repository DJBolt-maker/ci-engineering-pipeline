"""
controls/pid_algorithm.py
~~~~~~~~~~~~~~~~~~~~~~~~~~
PID control algorithm with parameter sweep support.

Designed to be exercised by a CI matrix sweep that tests many
(Kp, Ki, Kd) combinations against a reference plant model.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import NamedTuple

import numpy as np
from numpy.typing import NDArray


@dataclass
class PIDGains:
    """Tunable PID gains."""

    kp: float
    ki: float
    kd: float
    dt: float = 0.01
    output_min: float = -1000.0
    output_max: float = 1000.0


class StepResponse(NamedTuple):
    """Metrics from a step-response simulation."""

    rise_time_s: float        # Time to reach 90% of setpoint
    settling_time_s: float    # Time to stay within ±2% of setpoint
    overshoot_pct: float      # Peak overshoot [%]
    steady_state_error: float # Final error after settling
    stable: bool              # True if system settled within simulation window


def simulate_pid_response(
    gains: PIDGains,
    setpoint: float = 1.0,
    plant_tau: float = 2.0,
    plant_gain: float = 1.0,
    t_end: float = 20.0,
) -> tuple[NDArray[np.float64], NDArray[np.float64], NDArray[np.float64]]:
    """
    Simulate a closed-loop PID + first-order plant (Euler integration).

    Plant: G(s) = K / (τs + 1)

    Parameters
    ----------
    gains:
        PID gains.
    setpoint:
        Step input magnitude.
    plant_tau:
        Plant time constant [s].
    plant_gain:
        Plant DC gain.
    t_end:
        Simulation end time [s].

    Returns
    -------
    (time, output, control) arrays
    """
    dt = gains.dt
    n = int(t_end / dt)
    time = np.linspace(0.0, t_end, n)
    output = np.zeros(n)
    control = np.zeros(n)

    integral = 0.0
    prev_error = 0.0
    plant_state = 0.0   # First-order plant state

    for i in range(1, n):
        error = setpoint - output[i - 1]
        integral += error * dt
        derivative = (error - prev_error) / dt
        prev_error = error

        u = gains.kp * error + gains.ki * integral + gains.kd * derivative
        u = float(np.clip(u, gains.output_min, gains.output_max))
        control[i] = u

        # Euler integration of first-order plant: dy/dt = (K*u - y) / tau
        d_state = (plant_gain * u - plant_state) / plant_tau
        plant_state += d_state * dt
        output[i] = plant_state

    return time, output, control


def compute_step_response_metrics(
    time: NDArray[np.float64],
    output: NDArray[np.float64],
    setpoint: float = 1.0,
    settle_band: float = 0.02,
) -> StepResponse:
    """
    Compute standard step-response performance metrics.

    Parameters
    ----------
    time, output:
        Simulation time and output arrays.
    setpoint:
        Target value.
    settle_band:
        Fractional band for settling time (default ±2%).

    Returns
    -------
    StepResponse
    """
    sp = setpoint
    band = abs(sp) * settle_band

    # Rise time: first crossing of 90% of setpoint
    rise_idx = np.argmax(output >= 0.9 * sp) if sp > 0 else 0
    rise_time = float(time[rise_idx]) if rise_idx > 0 else float("inf")

    # Overshoot
    peak = float(output.max()) if sp > 0 else float(output.min())
    overshoot = max(0.0, (peak - sp) / abs(sp) * 100.0) if sp != 0 else 0.0

    # Settling time: last time output leaves ±band around setpoint
    in_band = np.abs(output - sp) <= band
    settled_indices = np.where(in_band)[0]
    if len(settled_indices) == 0:
        settling_time = float("inf")
        stable = False
    else:
        # Find the last time we left the band
        left_band = np.where(~in_band)[0]
        last_exit = left_band[left_band > settled_indices[0]]
        if len(last_exit) == 0:
            settling_time = float(time[settled_indices[0]])
            stable = True
        else:
            last_settle = np.where(in_band[last_exit[-1]:])[0]
            if len(last_settle) == 0:
                settling_time = float("inf")
                stable = False
            else:
                settling_time = float(time[last_exit[-1] + last_settle[0]])
                stable = True

    steady_state_error = abs(float(output[-1]) - sp)

    return StepResponse(
        rise_time_s=rise_time,
        settling_time_s=settling_time,
        overshoot_pct=overshoot,
        steady_state_error=steady_state_error,
        stable=stable,
    )
