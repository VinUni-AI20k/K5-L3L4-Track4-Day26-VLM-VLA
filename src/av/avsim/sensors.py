"""Sensor models for the multi-sensor fusion scenario.

All three sensors work on ground-truth boxes and return *object-level*
detections (what a perception front-end would output), not raw points.

* ``lidar``  - object centroid ``[x, y]`` in the ego frame (x forward, y left).
* ``radar``  - ``[range, bearing, range_rate]``; range_rate is the rate of
  change of range (negative = closing).
* ``camera`` - ``[range, bearing]`` where range comes from apparent size.

Noise grows with range; rain and night raise noise and dropout; occluded
objects are invisible to LiDAR and camera and only intermittently seen by radar.
Every sensor has its own latency (data arrive ``latency`` s after they were
taken) and the scenario can inject one hidden fault.
"""
from __future__ import annotations

import math

import numpy as np

from .geometry import ray_hits_rect, rect_corners, wrap_angle

__all__ = ["SENSOR_NAMES", "SENSOR_INFO", "LIDAR", "RADAR", "CAMERA", "nominal_noise", "to_world", "occlusion_fraction"]

LIDAR, RADAR, CAMERA = 0, 1, 2
SENSOR_NAMES = ("lidar", "radar", "camera")

SENSOR_INFO = {
    "lidar": {"code": 0, "rate_hz": 10, "latency_s": 0.10, "fields": ["x", "y"], "frame": "ego", "fov_deg": 180, "max_range_m": 70},
    "radar": {"code": 1, "rate_hz": 20, "latency_s": 0.05, "fields": ["range", "bearing", "range_rate"], "frame": "polar", "fov_deg": 70, "max_range_m": 120},
    "camera": {"code": 2, "rate_hz": 10, "latency_s": 0.08, "fields": ["range", "bearing"], "frame": "polar", "fov_deg": 100, "max_range_m": 60},
}
"""Static sensor facts that a student may rely on (rates, fields, latency, field of view)."""


def nominal_noise() -> dict:
    """Datasheet 1-sigma noise a student may use as a *starting point*.

    The real noise depends on range, rain and night, and one sensor has a
    hidden fault, so tuning these numbers from data is part of the exercise.
    """
    return {
        "lidar": {"x": 0.25, "y": 0.25},
        "radar": {"range": 0.4, "bearing": 0.03, "range_rate": 0.15},
        "camera": {"range_rel": 0.08, "bearing": 0.012},
    }


def occlusion_fraction(ox: float, oy: float, target, others) -> float:
    """Fraction of the target's width hidden from the sensor by other boxes.

    Args:
        ox: Sensor x (world).
        oy: Sensor y (world).
        target: ``(x, y, yaw, length, width)`` of the target.
        others: List of the same tuples for potential occluders.

    Returns:
        A number in ``[0, 1]`` (3 sample rays: centre and both sides).
    """
    tx, ty, tyaw, tl, tw = target
    ang = math.atan2(ty - oy, tx - ox)
    px, py = -math.sin(ang), math.cos(ang)
    rects = [rect_corners(*o[:3], o[3], o[4]) for o in others]
    hits = 0
    for off in (-0.35 * tw, 0.0, 0.35 * tw):
        qx, qy = tx + px * off, ty + py * off
        if any(ray_hits_rect(ox, oy, qx, qy, r) for r in rects):
            hits += 1
    return hits / 3.0


def to_world(ego_pose, sensor: int, z):
    """Convert measurements to world ``(x, y)`` positions.

    Args:
        ego_pose: Array ``(M, 3)`` of ``[x, y, yaw]`` of the ego at the time each
            measurement was taken.
        sensor: ``LIDAR``, ``RADAR`` or ``CAMERA`` (all rows of ``z`` must be that sensor).
        z: Array ``(M, 3)`` of measurement values (see module doc).

    Returns:
        Array ``(M, 2)`` of world positions.
    """
    ego_pose = np.atleast_2d(ego_pose)
    z = np.atleast_2d(z)
    if sensor == LIDAR:
        lx, ly = z[:, 0], z[:, 1]
    else:
        lx, ly = z[:, 0] * np.cos(z[:, 1]), z[:, 0] * np.sin(z[:, 1])
    c, s = np.cos(ego_pose[:, 2]), np.sin(ego_pose[:, 2])
    return np.stack([ego_pose[:, 0] + c * lx - s * ly, ego_pose[:, 1] + s * lx + c * ly], axis=1)
