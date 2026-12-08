"""Scripted lift teacher: instruction -> colour detection -> RGB-D centre -> min-jerk TCP plan.

From track4-sim-resources ``labs/arm_vla/policy.py`` (``parse_target``, ``ScriptedTeacher._plan``),
``labs/arm_perception/grasp.py`` (``lift_plan``) and ``physics_replay/execute.py`` (``Plan``, ``min_jerk``,
``waypoint_plan``), trimmed. It only reads the camera image, depth and calibration.
"""
from dataclasses import dataclass, field

import numpy as np

from . import transforms as tf
from .perception import CATEGORIES, ColorDetector, estimate_center, plausible_center

R_DOWN = np.array([[0.0, 1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, -1.0]])   # TCP z pointing down
COLOURS = {name: cid for cid, name in CATEGORIES.items()}


@dataclass
class Plan:
    """Per-control-tick TCP targets (50 Hz)."""
    timestamps: np.ndarray
    tcp_targets: np.ndarray
    gripper: np.ndarray
    segment: list = field(default_factory=list)


def min_jerk(a):
    return 10 * a ** 3 - 15 * a ** 4 + 6 * a ** 5


def waypoint_plan(start, waypoints, control_hz=50, t0=0.0) -> Plan:
    """Min-jerk interpolate ``(label, T_world_tcp, gripper, duration_s)`` waypoints from ``start``."""
    targets, grip, labels, prev = [], [], [], start
    for label, target, closed, duration in waypoints:
        steps = max(1, int(round(duration * control_hz)))
        for i in range(1, steps + 1):
            targets.append(tf.interpolate(prev, target, min_jerk(i / steps)))
            grip.append(closed)
            labels.append(label)
        prev = target
    n = len(targets)
    return Plan(t0 + np.arange(n) / control_hz, np.array(targets), np.array(grip, float), labels)


def lift_plan(start, center, control_hz=50) -> Plan:
    """Approach above, descend, close, lift 16 cm and hold. Fixed yaw: a bbox does not give orientation."""
    grasp = tf.make(R_DOWN, np.asarray(center) + [0, 0, .003])
    above = grasp.copy()
    above[2, 3] += .16
    return waypoint_plan(start, [("approach", above, 0., 1.5), ("descend", grasp, 0., 1.2), ("settle", grasp, 0., .4),
                                 ("close", grasp, 1., .8), ("lift", above, 1., 1.5), ("hold", above, 1., .6)], control_hz)


def parse_target(instruction):
    """'pick up the red cube' -> 1. Anything without exactly one known colour + 'cube' -> None."""
    words = instruction.lower().replace(",", " ").split()
    found = [COLOURS[w] for w in words if w in COLOURS]
    return found[0] if len(found) == 1 and "cube" in words else None


def perceive_cube(obs, calibration, instruction, detector=None):
    """Sensor-only cube estimate. Returns ``(center | None, failure | None)``."""
    target = parse_target(instruction)
    if target is None:
        return None, "unsupported_instruction"
    k, cam = calibration
    dets = [d for d in (detector or ColorDetector()).predict(obs["rgb"]) if d["category_id"] == target]
    if not dets:
        return None, "no_detection"
    best = max(dets, key=lambda d: d["bbox"][2] * d["bbox"][3])
    try:
        c = estimate_center(best, obs["depth"], k, cam)
    except ValueError:
        return None, "no_estimate"
    return (c, None) if plausible_center(c) else (None, "implausible_estimate")
