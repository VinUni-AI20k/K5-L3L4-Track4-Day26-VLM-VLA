"""Kinematic bicycle model (same constants and equations as the JavaScript core).

State is a length-6 array ``[x, y, yaw, v, steer, accel]``: position (m),
heading (rad, 0 = +x, counter-clockwise), speed (m/s, >= 0), front-wheel angle
(rad) and the last applied acceleration (m/s^2). The reference point is the
centre of the car; lf = lr = wheelbase / 2.
"""
from __future__ import annotations

import math
from types import MappingProxyType

import numpy as np

__all__ = ["CAR", "step_bicycle", "rollout", "STATE_NAMES"]

CAR = MappingProxyType(dict(
    wheelbase=2.8, length=4.6, width=1.9, height=1.5,
    max_steer=0.55, max_steer_rate=1.2, max_accel=3.0, max_brake=7.0,
))
"""Default passenger-car parameters (metres, radians, SI)."""

STATE_NAMES = ("x", "y", "yaw", "v", "steer", "accel")


def step_bicycle(state, steer: float, accel: float, dt: float = 0.05, p=CAR) -> np.ndarray:
    """Advance the bicycle model by ``dt`` seconds.

    Steering is clipped to ``max_steer`` and rate-limited to ``max_steer_rate``;
    acceleration is clipped to ``[-max_brake, max_accel]``; speed stays >= 0.

    Args:
        state: ``[x, y, yaw, v, steer, accel]``.
        steer: Commanded front-wheel angle (rad).
        accel: Commanded acceleration (m/s^2).
        dt: Step (s).
        p: Parameter mapping (see :data:`CAR`).

    Returns:
        The next state as a new array.
    """
    x, y, yaw, v, delta, _ = (float(s) for s in state)
    lr = p["wheelbase"] / 2.0
    target = max(-p["max_steer"], min(p["max_steer"], float(steer)))
    dmax = p["max_steer_rate"] * dt
    delta = delta + max(-dmax, min(dmax, target - delta))
    a = max(-p["max_brake"], min(p["max_accel"], float(accel)))
    v2 = max(0.0, v + a * dt)
    vm = 0.5 * (v + v2)
    beta = math.atan(0.5 * math.tan(delta))
    yaw2 = yaw + vm * math.sin(beta) / lr * dt
    ym = 0.5 * (yaw + yaw2) + beta
    return np.array([x + vm * math.cos(ym) * dt, y + vm * math.sin(ym) * dt, yaw2, v2, delta, a])


def rollout(state, controls, dt: float = 0.05, p=CAR) -> np.ndarray:
    """Simulate a sequence of ``(steer, accel)`` commands.

    Args:
        state: Initial state ``[x, y, yaw, v, steer, accel]``.
        controls: Array of shape ``(n, 2)``.
        dt: Step (s).
        p: Parameters.

    Returns:
        Array ``(n + 1, 6)`` including the initial state.
    """
    out = [np.asarray(state, float)]
    for u in controls:
        out.append(step_bicycle(out[-1], u[0], u[1], dt, p))
    return np.array(out)
