"""Multi-object tracking and motion forecasts (mirrors ``src/perception/tracker.js`` and ``forecast.js``).

Constant-velocity Kalman filter per track, Hungarian association on the
Mahalanobis distance with per-class gates, birth/confirmation/deletion by
hits and misses. With poses, tracking runs in each pose segment's world frame
(reset at segment changes); without poses it runs in the vehicle frame
(velocities are then relative to the ego vehicle).
"""
from __future__ import annotations

import math

import numpy as np

from .hungarian import hungarian
from .icp import to_world
from .once import wrap_pi

__all__ = ["TRACKER_DEFAULTS", "Tracker", "track_sequence", "motion_state", "predict_at", "predict_path", "evaluate_predictions"]

TRACKER_DEFAULTS = {
    "gate_base": {1: 2.0, 2: 2.5, 3: 3.0, 4: 1.5, 5: 1.0},
    "v_max": {1: 25.0, 2: 20.0, 3: 20.0, 4: 10.0, 5: 3.0},
    "q": {1: 2.0, 2: 1.5, 3: 1.5, 4: 1.5, 5: 1.0},
    "r": 0.25, "min_hits": 2, "max_misses": 2, "max_age": 3.0, "same_class": True,
    "chi2_gate": 13.8, "cross_sigma": 1.0, "anisotropic": True,
}


def _per(tab, cls):
    # per-class tables may come from JSON (string keys)
    if cls in tab:
        return tab[cls]
    if str(cls) in tab:
        return tab[str(cls)]
    return tab[1] if 1 in tab else tab["1"]


def _cv(dt, q):
    F = np.eye(4)
    F[0, 2] = F[1, 3] = dt
    a, b, c = dt ** 4 / 4 * q, dt ** 3 / 2 * q, dt ** 2 * q
    Q = np.array([[a, 0, b, 0], [0, a, 0, b], [b, 0, c, 0], [0, b, 0, c]], float)
    return F, Q


class Tracker:
    """Online tracker; call :meth:`step` once per frame (same rules as JavaScript)."""

    def __init__(self, config=None, **o):
        """``config``: a tuning config (:mod:`avsim.realdata.config`, same names as the viewer); ``**o`` override it."""
        self.o = dict(TRACKER_DEFAULTS)
        if config is not None:
            from .config import tracker_kwargs
            self.o.update(tracker_kwargs(config))
        self.o.update(o)
        self.tracks = []
        self.next_id = 1
        self.t = None

    def reset(self):
        """Delete all tracks (ids keep counting)."""
        self.tracks = []
        self.t = None

    def step(self, t: float, boxes):
        """Process one frame of box dicts (``x, y, yaw, cls`` + optional size). Returns ``(ids, states)``."""
        o = self.o
        dt = 0.0 if self.t is None else max(0.0, t - self.t)
        self.t = t
        for tr in self.tracks:
            if dt > 0:
                F, Q = _cv(dt, _per(o["q"], tr["cls"]))
                tr["x"] = F @ tr["x"]
                tr["P"] = F @ tr["P"] @ F.T + Q
        r2 = o["r"] * o["r"]
        cost = []
        for tr in self.tracks:
            P = tr["P"]
            a, b, d = P[0, 0] + r2, P[0, 1], P[1, 1] + r2
            det = a * d - b * b
            e_gate = _per(o["gate_base"], tr["cls"]) + _per(o["v_max"], tr["cls"]) * max(dt, 0.1)
            row = []
            for bx in boxes:
                if o["same_class"] and bx["cls"] != tr["cls"]:
                    row.append(math.inf)
                    continue
                ex, ey = bx["x"] - tr["x"][0], bx["y"] - tr["x"][1]
                if math.hypot(ex, ey) > e_gate:
                    row.append(math.inf)
                    continue
                m2 = (d * ex * ex - 2 * b * ex * ey + a * ey * ey) / det
                row.append(m2 if m2 <= o["chi2_gate"] else math.inf)
            cost.append(row)
        rtc = hungarian(cost)["row_to_col"] if (self.tracks and boxes) else [-1] * len(self.tracks)
        ids = [0] * len(boxes)
        H = np.array([[1, 0, 0, 0], [0, 1, 0, 0]], float)
        R = np.eye(2) * r2
        for r, c in enumerate(rtc):
            tr = self.tracks[r]
            if c < 0:
                tr["misses"] += 1
                continue
            bx = boxes[c]
            P = tr["P"]
            S = H @ P @ H.T + R
            K = P @ H.T @ np.linalg.inv(S)
            y = np.array([bx["x"], bx["y"]]) - H @ tr["x"]
            tr["x"] = tr["x"] + K @ y
            IKH = np.eye(4) - K @ H
            tr["P"] = IKH @ P @ IKH.T + K @ R @ K.T
            dy = wrap_pi(bx["yaw"] - tr["yaw"])
            if abs(dy) > math.pi / 2:
                dy = wrap_pi(dy - math.pi)
            if tr["hits"] >= 1 and dt > 0:
                tr["omega"] = max(-1.0, min(1.0, 0.5 * tr["omega"] + 0.5 * dy / dt))
            tr["yaw"] = wrap_pi(tr["yaw"] + dy)
            tr["hits"] += 1
            tr["misses"] = 0
            tr["last_t"] = t
            tr["dims"] = {k: bx.get(k) for k in ("len", "wid", "hgt", "z")}
            ids[c] = tr["id"]
        self.tracks = [tr for tr in self.tracks if not (tr["misses"] > o["max_misses"] or (tr["misses"] > 0 and tr["hits"] < o["min_hits"])
                                                        or t - tr["last_t"] > o["max_age"])]
        for c, bx in enumerate(boxes):
            if ids[c]:
                continue
            sa = _per(o["v_max"], bx["cls"]) / 2
            sc = min(o["cross_sigma"], sa) if o["anisotropic"] else sa
            ch, sh = math.cos(bx["yaw"]), math.sin(bx["yaw"])
            vxx = sa * sa * ch * ch + sc * sc * sh * sh
            vyy = sa * sa * sh * sh + sc * sc * ch * ch
            vxy = (sa * sa - sc * sc) * ch * sh
            P0 = np.array([[r2, 0, 0, 0], [0, r2, 0, 0], [0, 0, vxx, vxy], [0, 0, vxy, vyy]], float)
            tr = {"id": self.next_id, "cls": bx["cls"], "x": np.array([bx["x"], bx["y"], 0.0, 0.0]), "P": P0, "yaw": bx["yaw"], "omega": 0.0,
                  "hits": 1, "misses": 0, "last_t": t, "dims": {k: bx.get(k) for k in ("len", "wid", "hgt", "z")}}
            self.next_id += 1
            self.tracks.append(tr)
            ids[c] = tr["id"]
        return ids, [self.state_of(tr) for tr in self.tracks]

    def state_of(self, tr):
        """Public state dict of an internal track."""
        x, P = tr["x"], tr["P"]
        s = {"id": tr["id"], "cls": tr["cls"], "x": float(x[0]), "y": float(x[1]), "vx": float(x[2]), "vy": float(x[3]), "yaw": tr["yaw"],
             "omega": tr["omega"], "hits": tr["hits"], "misses": tr["misses"], "confirmed": tr["hits"] >= self.o["min_hits"],
             "sigma_pos": math.sqrt(max(0.0, (P[0, 0] + P[1, 1]) / 2)), "sigma_vel": math.sqrt(max(0.0, (P[2, 2] + P[3, 3]) / 2))}
        s.update(tr["dims"])
        return s


def track_sequence(frames, poses=None, config=None, **o):
    """Track boxes through a sequence.

    Args:
        frames: List of ``{"t", "boxes"}`` (vehicle frame) — e.g. ``[{"t": f["t"], "boxes": f["labels"]} for f in seq]``.
        poses: Poses from :func:`~avsim.realdata.icp.estimate_poses` (world mode) or None (vehicle mode).
        config: Tuning config (:mod:`avsim.realdata.config`; e.g. from the viewer's "Copy config to Python").
        **o: Overrides of :data:`TRACKER_DEFAULTS` (applied after ``config``).

    Returns:
        ``{"mode", "relative", "frames": [{"ids", "tracks"}], "histories": {id: [entries]}}``.
    """
    opts = {"anisotropic": poses is not None}
    opts.update(o)
    tracker = Tracker(config=config, **opts)
    out, hist, seg = [], {}, None
    for k, f in enumerate(frames):
        boxes, segment = f["boxes"], -1
        if poses is not None:
            p = poses[k]
            segment = p["segment"]
            if seg is not None and segment != seg:
                tracker.reset()
            seg = segment
            boxes = [to_world(p, b) for b in boxes]
        ids, states = tracker.step(f["t"], boxes)
        by_id = {s["id"]: s for s in states}
        for i, tid in enumerate(ids):
            hist.setdefault(tid, []).append({"frame": k, "t": f["t"], "x": boxes[i]["x"], "y": boxes[i]["y"], "yaw": boxes[i]["yaw"],
                                             "cls": boxes[i]["cls"], "segment": segment, "state": by_id.get(tid)})
        out.append({"ids": ids, "tracks": states})
    return {"mode": "world" if poses is not None else "vehicle", "relative": poses is None, "frames": out, "histories": hist}


def motion_state(s, min_speed: float = 1.0):
    """Track state -> ``{x, y, yaw, v, omega, sigma_pos, sigma_vel}`` (heading from velocity above ``min_speed``)."""
    v = math.hypot(s["vx"], s["vy"])
    return {"x": s["x"], "y": s["y"], "yaw": math.atan2(s["vy"], s["vx"]) if v > min_speed else s["yaw"], "v": v,
            "omega": s.get("omega") or 0.0, "sigma_pos": s.get("sigma_pos") or 0.3, "sigma_vel": s.get("sigma_vel") or 0.5}


def predict_at(kind: str, s, t: float):
    """Closed-form CV / CTRV position after ``t`` seconds."""
    if kind == "ctrv" and abs(s["omega"]) > 1e-3:
        yaw = s["yaw"] + s["omega"] * t
        return {"x": s["x"] + s["v"] / s["omega"] * (math.sin(yaw) - math.sin(s["yaw"])),
                "y": s["y"] + s["v"] / s["omega"] * (math.cos(s["yaw"]) - math.cos(yaw)), "yaw": yaw}
    return {"x": s["x"] + s["v"] * t * math.cos(s["yaw"]), "y": s["y"] + s["v"] * t * math.sin(s["yaw"]), "yaw": s["yaw"]}


def predict_path(kind: str, s, horizon: float = 3.0, step: float = 0.25):
    """Mean path with 1-sigma spread along/across (same growth model as ``core/predict.js``)."""
    a_lat = 1.3 if kind == "cv" else 0.5
    a_lon = 0.9
    sig_w = 0.1 if kind == "ctrv" else 0.0
    out = []
    t = 0.0
    while t <= horizon + 1e-9:
        p = predict_at(kind, s, t)
        sy = math.hypot(s["sigma_pos"], s["sigma_vel"] * t, 0.5 * a_lat * t * t, 0.5 * sig_w * s["v"] * t * t)
        sx = math.hypot(s["sigma_pos"], s["sigma_vel"] * t, 0.5 * a_lon * t * t)
        out.append(dict(p, t=t, sx=sx, sy=sy))
        t += step
    return out


def evaluate_predictions(tracked, horizon: float = 3.0, models=("cv", "ctrv"), min_hits: int = 2, fde_tol: float = 0.5):
    """ADE/FDE per model and class against the future measured positions of the same track (same sampling as JavaScript)."""
    res = {m: {"ade": 0.0, "fde": 0.0, "n": 0, "by_class": {}} for m in models}
    samples = []
    for tid in sorted(tracked["histories"]):
        h = tracked["histories"][tid]
        for k, e in enumerate(h):
            if not e["state"] or e["state"]["hits"] < min_hits:
                continue
            fut = []
            for j in range(k + 1, len(h)):
                dt = h[j]["t"] - e["t"]
                if h[j]["segment"] != e["segment"] or dt > horizon + 1e-6:
                    break
                if dt > 0:
                    fut.append((dt, h[j]["x"], h[j]["y"]))
            if not fut or fut[-1][0] < horizon - fde_tol:
                continue
            ms = motion_state(e["state"])
            for m in models:
                tot, last = 0.0, 0.0
                for dt, x, y in fut:
                    p = predict_at(m, ms, dt)
                    last = math.hypot(p["x"] - x, p["y"] - y)
                    tot += last
                ade = tot / len(fut)
                samples.append({"id": tid, "frame": e["frame"], "cls": e["cls"], "model": m, "ade": ade, "fde": last})
                r = res[m]
                r["ade"] += ade
                r["fde"] += last
                r["n"] += 1
                c = r["by_class"].setdefault(e["cls"], {"ade": 0.0, "fde": 0.0, "n": 0})
                c["ade"] += ade
                c["fde"] += last
                c["n"] += 1
    for m in models:
        r = res[m]
        if r["n"]:
            r["ade"] /= r["n"]
            r["fde"] /= r["n"]
        for c in r["by_class"].values():
            c["ade"] /= c["n"]
            c["fde"] /= c["n"]
    return {"horizon": horizon, "models": res, "samples": samples}
