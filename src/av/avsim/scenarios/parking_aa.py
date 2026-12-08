"""Motion planning and control family: a parking lot as an occupancy grid for A* / Hybrid A*.

The lot is ``width x height`` cells of ``cell`` metres. Occupied cells are
parked cars or islands. ``start`` and ``goal`` are free poses ``(x, y, yaw)`` in
metres / radians (world frame, origin at the lower-left corner of the grid). The goal heading is
nose-in (the car drives forward into the bay).
"""
from __future__ import annotations

import math

import numpy as np

from ..geometry import rect_corners, rects_overlap, wrap_angle
from ..rng import make_rng
from ..vehicle import CAR, step_bicycle
from ..world import Scenario, register


KAPPA_LIMIT = 0.40  # 1/m; the car's tightest turn is about 0.21 (0.55 rad of steering); generous because it is measured on 1 m chords


def _max_curvature(xy) -> float:
    """Largest ``|heading change| / 1 m`` of a polyline resampled every 1 m."""
    xy = np.asarray(xy, float)
    seg = np.hypot(*np.diff(xy, axis=0).T)
    cum = np.concatenate([[0.0], np.cumsum(seg)])
    if cum[-1] < 2.0:
        return 0.0
    u = np.arange(0.0, cum[-1], 1.0)
    q = np.stack([np.interp(u, cum, xy[:, 0]), np.interp(u, cum, xy[:, 1])], axis=1)
    h = np.arctan2(*np.diff(q, axis=0).T[::-1])
    return float(np.abs(np.angle(np.exp(1j * np.diff(h)))).max()) if len(h) > 1 else 0.0


@register("parking_aa")
class ParkingAA(Scenario):
    """Grid world with obstacles.

    Args:
        seed: Integer seed.
        width: Grid width in cells (default 48).
        height: Grid height in cells (default 32).
        cell: Cell size in metres (default 1.0).

    Attributes:
        grid (np.ndarray): ``(height, width)`` bool, ``True`` = occupied. Row index is y, column is x.
        start (tuple): ``(x, y, yaw)``.
        goal (tuple): ``(x, y, yaw)`` inside a free bay.
    """

    def __init__(self, seed: int, width: int = 48, height: int = 24, cell: float = 1.0, **kw):
        super().__init__(seed, width=width, height=height, cell=cell, **kw)
        self.W, self.H, self.cell = int(width), int(height), float(cell)
        self._build()
        self.reset()

    def _build(self):
        r = make_rng(self.seed, "lot")
        W, H = self.W, self.H
        g = np.zeros((H, W), bool)
        g[0, :] = g[-1, :] = True
        g[:, 0] = g[:, -1] = True
        depth = 5
        a0, a1 = 1 + depth, H - 1 - depth  # aisle rows [a0, a1)
        bays = []
        for up in (True, False):
            for x in range(3, W - 5, 4):
                bays.append((x, 1 if up else a1, up))
        # a barrier across the aisle with a 5-cell gap (a path must find it)
        bx0 = W // 2 - 1
        gap_y = int(r.integers(a0 + 1, a1 - 5))
        g[a0:a1, bx0:bx0 + 2] = True
        g[gap_y:gap_y + 5, bx0:bx0 + 2] = False
        right = [i for i, (bx, _, _) in enumerate(bays) if bx > bx0 + 4]
        free_bay = right[int(r.integers(0, len(right)))]
        self.bays = bays
        for i, (bx, by, up) in enumerate(bays):
            if i == free_bay or r.random() > 0.8:
                continue
            g[by:by + depth, bx:bx + 3] = True
        for _ in range(3):  # small islands
            ix, iy = int(r.integers(6, W - 6)), int(r.integers(a0 + 1, a1 - 2))
            if abs(ix - bx0) > 3 and abs(iy - gap_y) > 0:
                g[iy:iy + 2, ix:ix + 2] = True
        bx, by, up = bays[free_bay]
        g[by:by + depth, bx:bx + 3] = False
        gy = by + depth / 2.0
        self.goal = ((bx + 1.5) * self.cell, gy * self.cell, -math.pi / 2 if up else math.pi / 2)  # nose-in: forward-only planners can park
        sy = H / 2.0 + r.uniform(-2.0, 2.0)
        g[int(sy) - 2:int(sy) + 3, 1:10] = False
        self.start = (4.5 * self.cell, sy * self.cell, 0.0)
        self.grid = g
        self.gap_y = gap_y

    # ----- helpers for students and graders -----
    def cell_of(self, x: float, y: float):
        """Grid ``(row, col)`` of a world point."""
        return int(y // self.cell), int(x // self.cell)

    def point_free(self, x: float, y: float, margin: float = 0.0) -> bool:
        """Is a world point (with a clearance ``margin`` in metres) in free space?"""
        m = int(math.ceil(margin / self.cell))
        r0, c0 = self.cell_of(x, y)
        r_lo, r_hi, c_lo, c_hi = max(r0 - m, 0), min(r0 + m + 1, self.H), max(c0 - m, 0), min(c0 + m + 1, self.W)
        if r0 < 0 or c0 < 0 or r0 >= self.H or c0 >= self.W:
            return False
        return not self.grid[r_lo:r_hi, c_lo:c_hi].any()

    def pose_free(self, x: float, y: float, yaw: float) -> bool:
        """Does the car footprint at ``(x, y, yaw)`` avoid every occupied cell?"""
        corners = rect_corners(x, y, yaw, CAR["length"], CAR["width"])
        xs = [p[0] for p in corners]
        ys = [p[1] for p in corners]
        c_lo, c_hi = int(min(xs) // self.cell), int(max(xs) // self.cell)
        r_lo, r_hi = int(min(ys) // self.cell), int(max(ys) // self.cell)
        if c_lo < 0 or r_lo < 0 or c_hi >= self.W or r_hi >= self.H:
            return False
        sub = np.argwhere(self.grid[r_lo:r_hi + 1, c_lo:c_hi + 1])
        for rr, cc in sub:
            cell_rect = [(( cc + c_lo) * self.cell, (rr + r_lo) * self.cell), ((cc + c_lo + 1) * self.cell, (rr + r_lo) * self.cell),
                         ((cc + c_lo + 1) * self.cell, (rr + r_lo + 1) * self.cell), ((cc + c_lo) * self.cell, (rr + r_lo + 1) * self.cell)]
            if rects_overlap(corners, cell_rect):
                return False
        return True

    def check_path(self, path, clearance: float = 0.9) -> dict:
        """Validate a path.

        Args:
            path: Array ``(n, 2)`` of ``[x, y]`` or ``(n, 3)`` of ``[x, y, yaw]`` waypoints (m, rad).
                For ``(n, 3)`` paths the full car footprint is checked; for 2D paths a disc of
                radius ``clearance``.
            clearance: Disc radius for 2D paths (m).

        Returns:
            dict ``{'valid', 'length_m', 'collision_free', 'reaches_goal', 'max_step_m', 'n',
            'max_curvature', 'curvature_ok'}``. ``max_curvature`` (1/m) is measured on the path resampled every
            1 m; ``curvature_ok`` means the car can drive it (at most ``KAPPA_LIMIT = 0.40``; the bicycle model
            turns at about 0.21; the real test is the path-follow run). ``valid`` does not depend on curvature.
        """
        p = np.asarray(path, float)
        if p.ndim != 2 or p.shape[0] < 2 or p.shape[1] < 2:
            return {"valid": False, "length_m": 0.0, "collision_free": False, "reaches_goal": False, "max_step_m": 0.0, "n": 0}
        seg = np.hypot(np.diff(p[:, 0]), np.diff(p[:, 1]))
        # sample finely so that diagonal jumps cannot cut corners
        ok = True
        for i in range(len(p) - 1):
            m = max(1, int(math.ceil(seg[i] / 0.25)))
            for q in range(m + 1):
                u = q / m
                x, y = p[i, 0] + (p[i + 1, 0] - p[i, 0]) * u, p[i, 1] + (p[i + 1, 1] - p[i, 1]) * u
                if p.shape[1] >= 3:
                    yaw = p[i, 2] + wrap_angle(p[i + 1, 2] - p[i, 2]) * u
                    ok = self.pose_free(x, y, yaw)
                else:
                    ok = self.point_free(x, y, clearance * 0.5 if clearance > 0.5 else 0.0)
                if not ok:
                    break
            if not ok:
                break
        kmax = _max_curvature(p[:, :2])
        gx, gy, _ = self.goal
        sx, sy, _ = self.start
        reaches = math.hypot(p[-1, 0] - gx, p[-1, 1] - gy) < 1.5 and math.hypot(p[0, 0] - sx, p[0, 1] - sy) < 1.5
        return {"valid": bool(ok and reaches), "length_m": float(seg.sum()), "collision_free": bool(ok),
                "reaches_goal": bool(reaches), "max_step_m": float(seg.max()) if len(seg) else 0.0, "n": int(len(p)),
                "max_curvature": kmax, "curvature_ok": bool(kmax <= KAPPA_LIMIT)}

    # ----- gym-style car in the lot (used by the path-follow check) -----
    def reset(self, seed=None):
        """Place the car at ``start`` and return the observation."""
        if seed is not None and int(seed) != self.seed:
            self.seed = int(seed)
            self._build()
        x, y, yaw = self.start
        self.state = np.array([x, y, yaw, 0.0, 0.0, 0.0])
        self.k = 0
        self.hist = [self.state.copy()]
        self.collided = False
        return self.observe()

    def observe(self) -> dict:
        """``{'t', 'ego', 'goal', 'grid'}``."""
        return {"t": self.k * self.dt, "ego": self.state.copy(), "goal": np.array(self.goal), "grid": self.grid}

    def step(self, action):
        """Advance the car one 20 Hz step. Returns ``(obs, done, info)``."""
        self.state = step_bicycle(self.state, action[0], action[1], self.dt)
        self.k += 1
        self.hist.append(self.state.copy())
        if not self.pose_free(*self.state[:3]):
            self.collided = True
        gx, gy, _ = self.goal
        d = math.hypot(self.state[0] - gx, self.state[1] - gy)
        done = self.collided or d < 0.6 or self.k * self.dt > 120
        return self.observe(), done, {"collision": self.collided, "dist_goal": d, "t": self.k * self.dt}

    def follow(self, path, speed: float = 1.5, lookahead: float = 1.0, max_time: float = 120.0) -> dict:
        """Built-in path-follow check: drive the path with pure pursuit at low speed.

        Args:
            path: ``(n, 2)`` or ``(n, 3)`` waypoints (m).
            speed: Target speed (m/s).
            lookahead: Pure-pursuit look-ahead (m).
            max_time: Time limit (s).

        Returns:
            dict ``{'reached', 'collision', 'max_cte', 'time', 'traj'}``.
        """
        p = np.asarray(path, float)[:, :2]
        self.reset()
        cum = np.concatenate([[0.0], np.cumsum(np.hypot(*np.diff(p, axis=0).T))])
        max_cte, reached = 0.0, False
        for _ in range(int(max_time / self.dt)):
            x, y, yaw, v = self.state[:4]
            i = int(np.argmin((p[:, 0] - x) ** 2 + (p[:, 1] - y) ** 2))
            max_cte = max(max_cte, float(math.hypot(p[i, 0] - x, p[i, 1] - y)))
            j = int(np.searchsorted(cum, cum[i] + lookahead))
            j = min(j, len(p) - 1)
            dx, dy = p[j, 0] - x, p[j, 1] - y
            ly = -math.sin(yaw) * dx + math.cos(yaw) * dy
            l2 = max(dx * dx + dy * dy, 1e-6)
            steer = math.atan2(2 * CAR["wheelbase"] * ly, l2)
            dist_goal = float(np.hypot(p[-1, 0] - x, p[-1, 1] - y))
            vt = min(speed, 0.6 + 0.8 * dist_goal)
            _, done, info = self.step((steer, 1.5 * (vt - v)))
            if dist_goal < 0.7:
                reached = True
                break
            if done:
                break
        return {"reached": reached, "collision": self.collided, "max_cte": max_cte, "time": self.k * self.dt, "traj": np.array(self.hist)}

    def to_log_world(self) -> dict:
        """Road and obstacle description for logs."""
        return {"type": "lot", "width": self.W * self.cell, "height": self.H * self.cell, "cell": self.cell}
