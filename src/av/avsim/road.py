"""Roads with Frenet coordinates.

A road is a centre-line sampled every ``ds`` metres. ``s`` is the arclength
along it and ``d`` the lateral offset, **positive to the left** of the driving
direction. Lanes are numbered from the right: lane 0 is the rightmost and
``lane_d(i) = (i - (lanes - 1) / 2) * lane_width`` (same as the JavaScript core).
"""
from __future__ import annotations

import math

import numpy as np

__all__ = ["Road", "straight_road", "curved_highway"]


class Road:
    """Centre-line road with Frenet conversion.

    Args:
        xs: Centre-line x samples (m), uniformly spaced in arclength.
        ys: Centre-line y samples (m).
        lanes: Number of lanes.
        lane_width: Lane width (m).
        ds: Spacing of the samples (m).

    Attributes:
        xs, ys, yaws (np.ndarray): centre-line samples and headings.
        s (np.ndarray): arclength of each sample.
        kappa (np.ndarray): signed curvature (1/m, positive = turning left).
        length (float): total length (m).
        half_width (float): half of ``lanes * lane_width`` (m).
    """

    def __init__(self, xs, ys, lanes: int = 3, lane_width: float = 3.7, ds: float = 1.0):
        self.xs = np.asarray(xs, float)
        self.ys = np.asarray(ys, float)
        self.ds = float(ds)
        self.lanes = int(lanes)
        self.lane_width = float(lane_width)
        n = len(self.xs)
        self.n = n
        dx = np.gradient(self.xs)
        dy = np.gradient(self.ys)
        self.yaws = np.unwrap(np.arctan2(dy, dx))
        self.s = np.arange(n) * self.ds
        self.kappa = np.gradient(self.yaws, self.ds)
        self.length = float(self.s[-1])
        self.half_width = self.lanes * self.lane_width / 2.0

    # ----- lanes -----
    def lane_d(self, i):
        """Lateral offset of the centre of lane ``i`` (0 = rightmost)."""
        return (np.asarray(i) - (self.lanes - 1) / 2.0) * self.lane_width

    def lane_index(self, d):
        """Index of the lane containing lateral offset ``d`` (clipped to valid lanes)."""
        idx = np.floor(np.asarray(d) / self.lane_width + self.lanes / 2.0)
        return np.clip(idx, 0, self.lanes - 1).astype(int)

    # ----- Frenet <-> world -----
    def at(self, s):
        """Centre-line pose at arclength ``s``.

        Args:
            s: Scalar or array of arclengths (m); outside the road the centre line
                continues straight.

        Returns:
            ``(x, y, yaw)`` with the same shape as ``s``.
        """
        s = np.asarray(s, float)
        sc = np.clip(s, 0.0, self.length - 1e-9)
        f = sc / self.ds
        i = np.floor(f).astype(int)
        u = f - i
        j = np.minimum(i + 1, self.n - 1)
        x = self.xs[i] + (self.xs[j] - self.xs[i]) * u
        y = self.ys[i] + (self.ys[j] - self.ys[i]) * u
        yaw = self.yaws[i] + (self.yaws[j] - self.yaws[i]) * u
        # straight extrapolation before the start and after the end
        over = s - sc
        return x + np.cos(yaw) * over, y + np.sin(yaw) * over, yaw

    def curvature_at(self, s):
        """Signed curvature at arclength ``s`` (1/m)."""
        s = np.clip(np.asarray(s, float), 0.0, self.length)
        return np.interp(s, self.s, self.kappa)

    def to_xy(self, s, d):
        """Frenet to world.

        Args:
            s: Arclength (scalar or array).
            d: Lateral offset (scalar or array), positive left.

        Returns:
            ``(x, y, yaw)`` where ``yaw`` is the road heading at ``s``.
        """
        x, y, yaw = self.at(s)
        d = np.asarray(d, float)
        return x - np.sin(yaw) * d, y + np.cos(yaw) * d, yaw

    def project(self, x, y, hint=None):
        """World to Frenet (nearest centre-line sample, refined along the tangent).

        Args:
            x: World x (scalar or array).
            y: World y (scalar or array, same shape).
            hint: Optional arclength guess; only samples within +-80 m are
                searched (faster and avoids picking the wrong part of a bend).

        Returns:
            ``(s, d, yaw)`` with ``yaw`` the road heading there.
        """
        x = np.asarray(x, float)
        y = np.asarray(y, float)
        scalar = x.ndim == 0
        x1, y1 = np.atleast_1d(x), np.atleast_1d(y)
        if hint is not None:
            lo = max(0, int((hint - 80.0) / self.ds))
            hi = min(self.n, int((hint + 80.0) / self.ds) + 1)
        else:
            lo, hi = 0, self.n
        px, py = self.xs[lo:hi], self.ys[lo:hi]
        d2 = (x1[:, None] - px[None, :]) ** 2 + (y1[:, None] - py[None, :]) ** 2
        k = np.argmin(d2, axis=1) + lo
        yaw = self.yaws[k]
        dx, dy = x1 - self.xs[k], y1 - self.ys[k]
        along = dx * np.cos(yaw) + dy * np.sin(yaw)
        d = -dx * np.sin(yaw) + dy * np.cos(yaw)
        s = k * self.ds + along
        if scalar:
            return float(s[0]), float(d[0]), float(yaw[0])
        return s, d, yaw

    def lookahead(self, s0: float, n: int = 50, step: float = 2.0) -> np.ndarray:
        """Centre-line samples ahead of ``s0``.

        Returns:
            Array ``(n, 4)`` of ``[x, y, yaw, curvature]`` at ``s0 + k * step``.
        """
        ss = s0 + step * np.arange(n)
        x, y, yaw = self.at(ss)
        return np.stack([x, y, yaw, self.curvature_at(ss)], axis=1)

    def to_dict(self, max_points: int = 2000) -> dict:
        """Serialisable description used in logs (centre-line every ``ds`` metres)."""
        return {
            "type": "polyline", "lanes": self.lanes, "laneWidth": self.lane_width, "closed": False,
            "xs": [round(float(v), 2) for v in self.xs[:max_points]],
            "ys": [round(float(v), 2) for v in self.ys[:max_points]],
        }


def straight_road(length: float = 800.0, lanes: int = 3, lane_width: float = 3.7, x0: float = 0.0) -> Road:
    """Straight road along +x starting at ``x0``."""
    n = int(round(length)) + 1
    return Road(x0 + np.arange(n, dtype=float), np.zeros(n), lanes, lane_width, 1.0)


def curved_highway(length: float = 1400.0, lanes: int = 3, lane_width: float = 3.7, curve_start: float = 320.0,
                   curve_len: float = 260.0, angle_deg: float = 38.0, ramp: float = 50.0) -> Road:
    """Straight - smooth left bend - straight.

    Curvature rises and falls with cosine ramps (no jump in curvature), so the
    bend can be driven with a pure-pursuit or Stanley controller.

    Args:
        length: Total length (m).
        lanes: Lane count.
        lane_width: Lane width (m).
        curve_start: Where the bend starts (m).
        curve_len: Length of the bend including ramps (m).
        angle_deg: Total heading change (degrees, positive = left).
        ramp: Length of each curvature ramp (m).
    """
    n = int(round(length)) + 1
    s = np.arange(n, dtype=float)
    kmax = math.radians(angle_deg) / (curve_len - ramp)
    k = np.zeros(n)
    rel = s - curve_start
    up = (rel >= 0) & (rel < ramp)
    k[up] = kmax * 0.5 * (1 - np.cos(math.pi * rel[up] / ramp))
    mid = (rel >= ramp) & (rel < curve_len - ramp)
    k[mid] = kmax
    dn = (rel >= curve_len - ramp) & (rel < curve_len)
    k[dn] = kmax * 0.5 * (1 + np.cos(math.pi * (rel[dn] - (curve_len - ramp)) / ramp))
    yaw = np.concatenate([[0.0], np.cumsum(0.5 * (k[1:] + k[:-1]))])
    ym = np.concatenate([[0.0], 0.5 * (yaw[1:] + yaw[:-1])])
    xs = np.concatenate([[0.0], np.cumsum(np.cos(ym[1:]))])
    ys = np.concatenate([[0.0], np.cumsum(np.sin(ym[1:]))])
    return Road(xs, ys, lanes, lane_width, 1.0)
