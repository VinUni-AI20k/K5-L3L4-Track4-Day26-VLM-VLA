"""Planar point-to-line ICP odometry (mirrors ``src/perception/icp.js``).

A relative motion ``(tx, ty, theta)`` maps the current scan into the previous
scan's frame: ``p_prev = R(theta) p_cur + t`` (vehicle frame, x forward, y left).
World poses ``(x, y, yaw)`` are expressed in the frame of the first scan of the
pose segment; a segment restarts where a registration is rejected (time gap
over ``max_gap``, too few inliers, high residual, degenerate geometry or an
implausible motion).
"""
from __future__ import annotations

import math
import time

import numpy as np

from .ground import ransac_ground, voxel_down_2d
from .nn import Grid2D
from .once import wrap_pi

__all__ = ["prepare_scan", "make_target", "icp2d", "icp_quality", "coarse_inits", "Odometry", "estimate_poses",
           "segments_of", "to_world", "to_vehicle", "ICP_DEFAULTS"]

ICP_DEFAULTS = {"max_gap": 3.0, "max_rms": 0.2, "min_inlier": 0.2, "min_eig": 0.02, "max_speed": 45.0, "max_yaw_rate": 1.2, "max_accel": 6.0}


def _js_round(x):
    return math.floor(x + 0.5)


def prepare_scan(xyz, min_range=3.0, max_range=60.0, h_min=0.3, h_max=4.0, voxel=0.3, target=5000, seed=1, ground=None):
    """Crop, remove ground (RANSAC), keep a height band and BEV-downsample to about ``target`` points."""
    p = np.asarray(xyz, np.float32).reshape(-1, 3)
    g = ground or ransac_ground(p, seed=seed, max_range=30)
    pd = p.astype(np.float64)
    r2 = pd[:, 0] ** 2 + pd[:, 1] ** 2
    h = g["height"]
    mask = (r2 >= min_range ** 2) & (r2 <= max_range ** 2) & (h >= h_min) & (h <= h_max)
    v = voxel
    d = voxel_down_2d(p, v, mask)
    k = 0
    while k < 4 and d["n"] > target * 1.25:
        v = v * math.sqrt(d["n"] / target)
        v = _js_round(v * 1000) / 1000
        d = voxel_down_2d(p, v, mask)
        k += 1
    return {"n": d["n"], "x": d["x"], "y": d["y"], "voxel": v}


def make_target(s, radius=None, max_ratio=0.6):
    """Add line normals (PCA of neighbours within ``radius``) and a NN structure."""
    rad = radius or max(1.0, 3 * s["voxel"])
    g = Grid2D(s["x"], s["y"], cell=rad)
    idx, ok = g.radius_padded(rad)
    x, y = s["x"], s["y"]
    cnt = ok.sum(1)
    w = ok.astype(float)
    safe = np.maximum(cnt, 1)
    mx = (x[idx] * w).sum(1) / safe
    my = (y[idx] * w).sum(1) / safe
    ex = (x[idx] - mx[:, None]) * w
    ey = (y[idx] - my[:, None]) * w
    a = (ex * ex).sum(1)
    b = (ex * ey).sum(1)
    d = (ey * ey).sum(1)
    tr, det = a + d, a * d - b * b
    disc = np.sqrt(np.maximum(0, tr * tr / 4 - det))
    l1, l2 = tr / 2 + disc, tr / 2 - disc
    good = (cnt >= 3) & (l1 > 1e-12)
    good &= np.where(l1 > 1e-12, l2 / np.where(l1 > 1e-12, l1, 1), 1) <= max_ratio
    th = 0.5 * np.arctan2(2 * b, a - d)
    s["nx"] = np.where(good, -np.sin(th), 0.0)
    s["ny"] = np.where(good, np.cos(th), 0.0)
    s["ok"] = good
    s["nn"] = Grid2D(x, y, cell=1.5)
    return s


def _residuals(src, tgt, tx, ty, th, dmax):
    c, s = math.cos(th), math.sin(th)
    px, py = src["x"], src["y"]
    qx = c * px - s * py + tx
    qy = s * px + c * py + ty
    j, _ = tgt["nn"].nearest(qx, qy, dmax)
    use = j >= 0
    jj = np.where(use, j, 0)
    use &= tgt["ok"][jj]
    nx, ny = tgt["nx"][jj], tgt["ny"][jj]
    r = nx * (qx - tgt["x"][jj]) + ny * (qy - tgt["y"][jj])
    return use, r, nx, ny, px, py, c, s


def icp_quality(src, tgt, T, inlier=0.3, dmax=0.5):
    """RMS / inlier ratio / normal-scatter eigenvalue of a registration (dict)."""
    use, r, nx, ny, *_ = _residuals(src, tgt, T["tx"], T["ty"], T["theta"], dmax)
    use = use & (np.abs(r) <= inlier)
    n = int(use.sum())
    if not n:
        return {"rms": math.inf, "inlier_ratio": 0.0, "min_eig": 0.0, "inliers": 0}
    rr = r[use]
    a, b, d = (nx[use] ** 2).mean(), (nx[use] * ny[use]).mean(), (ny[use] ** 2).mean()
    tr, det = a + d, a * d - b * b
    return {"rms": math.sqrt(float((rr * rr).sum()) / n), "inlier_ratio": n / src["n"] if src["n"] else 0.0,
            "min_eig": float(tr / 2 - math.sqrt(max(0.0, tr * tr / 4 - det))), "inliers": n}


def _solve_sym3(a, b, c, d, e, f, r0, r1, r2):
    A00, A01, A02 = d * f - e * e, c * e - b * f, b * e - c * d
    det = a * A00 + b * A01 + c * A02
    if abs(det) < 1e-12:
        return None
    A11, A12, A22 = a * f - c * c, b * c - a * e, a * d - b * b
    return ((A00 * r0 + A01 * r1 + A02 * r2) / det, (A01 * r0 + A11 * r1 + A12 * r2) / det, (A02 * r0 + A12 * r1 + A22 * r2) / det)


def icp2d(src, tgt, init, iters=30, d_max=3.0, d_min=0.5, decay=0.8, huber=0.1, inlier=0.3, tol=1e-4):
    """Gauss-Newton point-to-line ICP with Huber weights (same schedule as JavaScript)."""
    tx, ty, th = init["tx"], init["ty"], init["theta"]
    it, converged, dm = 0, False, d_max
    while it < iters:
        use, r, nx, ny, px, py, c, s = _residuals(src, tgt, tx, ty, th, dm)
        if int(use.sum()) < 10:
            break
        r, nx, ny, px, py = r[use], nx[use], ny[use], px[use], py[use]
        ar = np.abs(r)
        w = np.where(ar <= huber, 1.0, huber / np.maximum(ar, 1e-300))
        j2 = nx * (-s * px - c * py) + ny * (c * px - s * py)
        h00, h01, h02 = (w * nx * nx).sum(), (w * nx * ny).sum(), (w * nx * j2).sum()
        h11, h12, h22 = (w * ny * ny).sum(), (w * ny * j2).sum(), (w * j2 * j2).sum()
        g0, g1, g2 = (w * nx * r).sum(), (w * ny * r).sum(), (w * j2 * r).sum()
        dx = _solve_sym3(h00, h01, h02, h11, h12, h22, -g0, -g1, -g2)
        if dx is None:
            break
        tx += dx[0]
        ty += dx[1]
        th += dx[2]
        dm = max(d_min, dm * decay)
        it += 1
        if abs(dx[0]) < tol and abs(dx[1]) < tol and abs(dx[2]) < tol * 0.2 and dm <= d_min:
            converged = True
            break
    q = icp_quality(src, tgt, {"tx": tx, "ty": ty, "theta": th}, inlier=inlier, dmax=d_min)
    return {"tx": float(tx), "ty": float(ty), "theta": wrap_pi(float(th)), "rms": q["rms"], "inlier_ratio": q["inlier_ratio"],
            "iters": it, "converged": converged, "min_eig": q["min_eig"]}


def register_multi(src, tgt, inits, accept=None, **o):
    """Run ICP from several guesses; keep the most inliers (then the lowest RMS). With ``accept``
    (a plausibility test), the best result passing it wins over better-scoring ones that fail."""
    def better(r, b):
        return b is None or r["inlier_ratio"] > b["inlier_ratio"] + 1e-9 or (abs(r["inlier_ratio"] - b["inlier_ratio"]) <= 1e-9 and r["rms"] < b["rms"])

    best = best_ok = None
    for k, g in enumerate(inits):
        r = dict(icp2d(src, tgt, g, **o), init=k)
        if better(r, best):
            best = r
        if accept is not None and accept(r) and better(r, best_ok):
            best_ok = r
    return best_ok or best


def coarse_inits(src, tgt, dt, speeds=None, yaw_rates=(0.0,), keep=2, stride=3):
    """Score forward motions ``v * dt`` by loose correspondences; return the best guesses."""
    sp = speeds if speeds is not None else [i - 5 for i in range(41)]
    m = -(-src["n"] // stride)
    sub = {"n": m, "x": src["x"][::stride][:m], "y": src["y"][::stride][:m]}
    cand = []
    for w in yaw_rates:
        for v in sp:
            g = {"tx": v * dt, "ty": 0.0, "theta": w * dt}
            cand.append((g, icp_quality(sub, tgt, g, inlier=0.5, dmax=1.0)["inliers"]))
    cand.sort(key=lambda c: -c[1])  # stable, like Array.prototype.sort
    return [c[0] for c in cand[:keep]]


class Odometry:
    """Incremental odometry; call :meth:`push` per scan in time order.

    Args:
        **o: Overrides of :data:`ICP_DEFAULTS` plus ``prepare``, ``target``, ``icp``, ``search`` dicts.
    """

    def __init__(self, **o):
        self.o = dict(ICP_DEFAULTS, prepare={}, target={}, icp={}, search={})
        self.o.update(o)
        self.prev = None
        self.vel = None
        self.pose = None
        self.segment = -1

    def _ok(self, r, dt):
        o = self.o
        acc_ok = self.vel is None or math.hypot(r["tx"] / dt - self.vel[0], r["ty"] / dt - self.vel[1]) <= o["max_accel"] * dt
        return (r["inlier_ratio"] >= o["min_inlier"] and r["rms"] <= o["max_rms"] and r["min_eig"] >= o["min_eig"] and acc_ok
                and math.hypot(r["tx"], r["ty"]) <= o["max_speed"] * dt and abs(r["theta"]) <= o["max_yaw_rate"] * dt)

    def push(self, t: float, xyz) -> dict:
        """Add a scan; returns the pose estimate dict (same fields as JavaScript, snake_case)."""
        t0 = time.perf_counter()
        o = self.o
        scan = make_target(prepare_scan(xyz, **o["prepare"]), **o["target"])
        reliable, reason, rel, rms, inl = True, "", None, 0.0, 1.0
        if self.prev is None:
            reliable, reason = False, "first"
        else:
            dt = t - self.prev[0]
            if not dt > 0 or dt > o["max_gap"]:
                reliable, reason = False, f"gap {dt:.2f} s"
            else:
                tgt = self.prev[1]
                inits = coarse_inits(scan, tgt, dt, **o["search"])
                if self.vel is not None:
                    inits.insert(0, {"tx": self.vel[0] * dt, "ty": self.vel[1] * dt, "theta": self.vel[2] * dt})
                r = register_multi(scan, tgt, inits, accept=lambda q: self._ok(q, dt), **o["icp"])
                rel = {"tx": r["tx"], "ty": r["ty"], "theta": r["theta"]}
                rms, inl = r["rms"], r["inlier_ratio"]
                if not self._ok(r, dt):
                    reliable = False
                    if r["inlier_ratio"] < o["min_inlier"]:
                        reason = f"inliers {r['inlier_ratio']:.2f}"
                    elif r["rms"] > o["max_rms"]:
                        reason = f"rms {r['rms']:.3f}"
                    elif r["min_eig"] < o["min_eig"]:
                        reason = "degenerate"
                    else:
                        reason = "implausible motion"
                else:
                    self.vel = (r["tx"] / dt, r["ty"] / dt, r["theta"] / dt)
        if not reliable:
            self.segment += 1
            self.pose = (0.0, 0.0, 0.0)
            self.vel = None
        else:
            x, y, yaw = self.pose
            c, s = math.cos(yaw), math.sin(yaw)
            self.pose = (x + c * rel["tx"] - s * rel["ty"], y + s * rel["tx"] + c * rel["ty"], wrap_pi(yaw + rel["theta"]))
        self.prev = (t, scan)
        x, y, yaw = self.pose
        return {"x": x, "y": y, "yaw": yaw, "t": t, "segment": self.segment, "reliable": reliable, "reason": reason, "rel": rel,
                "rms": rms, "inlier_ratio": inl, "points": scan["n"], "ms": (time.perf_counter() - t0) * 1000}


def segments_of(poses):
    """Consecutive frames sharing a segment id, as ``[{segment, start, end}]`` (inclusive)."""
    out = []
    for i, p in enumerate(poses):
        if out and out[-1]["segment"] == p["segment"]:
            out[-1]["end"] = i
        else:
            out.append({"segment": p["segment"], "start": i, "end": i})
    return out


def estimate_poses(seq_or_frames, **o):
    """Poses for a :class:`~avsim.realdata.discover.Sequence` or a list of ``{t, xyz}`` dicts.

    Returns:
        ``{"poses": [...], "segments": [...]}``.
    """
    odo = Odometry(**o)
    poses = [odo.push(f["t"], f["xyz"]) for f in seq_or_frames]
    return {"poses": poses, "segments": segments_of(poses)}


def to_world(pose, b):
    """Vehicle-frame box/point dict -> world (pose = dict with x, y, yaw)."""
    c, s = math.cos(pose["yaw"]), math.sin(pose["yaw"])
    o = dict(b)
    o["x"], o["y"] = pose["x"] + c * b["x"] - s * b["y"], pose["y"] + s * b["x"] + c * b["y"]
    if "yaw" in b:
        o["yaw"] = wrap_pi(b["yaw"] + pose["yaw"])
    return o


def to_vehicle(pose, b):
    """Inverse of :func:`to_world`."""
    c, s = math.cos(pose["yaw"]), math.sin(pose["yaw"])
    dx, dy = b["x"] - pose["x"], b["y"] - pose["y"]
    o = dict(b)
    o["x"], o["y"] = c * dx + s * dy, -s * dx + c * dy
    if "yaw" in b:
        o["yaw"] = wrap_pi(b["yaw"] - pose["yaw"])
    return o
