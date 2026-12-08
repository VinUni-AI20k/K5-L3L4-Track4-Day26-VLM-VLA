"""Tuning configuration (same names, defaults and bounds as ``src/core/config.js``).

A config is a nested dict by topic: ``detection``, ``tracking``, ``prediction``, ``planner``, ``risk``, ``icp``,
``classical``. The viewer's "Copy config to Python" button writes one; :func:`validate` fills the missing values
with defaults and clamps the rest, :func:`tracker_kwargs` and friends turn it into the keyword arguments of the
:mod:`avsim.realdata` functions::

    from avsim.realdata import config as avcfg
    cfg = avcfg.validate({"tracking": {"r": 0.4, "min_hits": 3}})
    tracked = rd.track(frames, poses=poses, config=cfg)
"""
from __future__ import annotations

import copy
import math
import re

__all__ = ["SPECS", "PARAMS", "GROUPS", "PRESETS", "default_config", "validate", "validate_report", "get_path", "set_path",
           "tracker_kwargs", "icp_kwargs", "pipeline_kwargs", "frenet_kwargs", "astar_kwargs", "preset_config"]

# (path, default, min, max, step, unit[, options])
SPECS = [
    # detection source fed to tracking, prediction and planning
    ('detection.source', 'labels', None, None, None, '', ['labels', 'noisy', 'classical']),
    ('detection.noise_pos', 0.3, 0, 1.5, 0.05, 'm'),
    ('detection.dropout', 0.1, 0, 0.6, 0.02, ''),
    ('detection.false_pos', 0.5, 0, 4, 0.25, '/frame'),
    ('detection.seed', 1, 1, 99, 1, ''),
    # tracking: constant-velocity Kalman filter + Hungarian association
    ('tracking.q.1', 2.0, 0.05, 20, 0.05, 'm²/s³'),
    ('tracking.q.2', 1.5, 0.05, 20, 0.05, 'm²/s³'),
    ('tracking.q.3', 1.5, 0.05, 20, 0.05, 'm²/s³'),
    ('tracking.q.4', 1.5, 0.05, 20, 0.05, 'm²/s³'),
    ('tracking.q.5', 1.0, 0.05, 20, 0.05, 'm²/s³'),
    ('tracking.r', 0.25, 0.02, 2, 0.01, 'm'),
    ('tracking.chi2_gate', 13.8, 1, 50, 0.1, ''),
    ('tracking.min_hits', 2, 1, 8, 1, ''),
    ('tracking.max_misses', 2, 0, 10, 1, ''),
    ('tracking.max_age', 3.0, 0.5, 10, 0.1, 's'),
    # prediction
    ('prediction.model', 'ctrv', None, None, None, '', ['cv', 'ctrv']),
    ('prediction.horizon', 3.0, 1, 6, 0.25, 's'),
    ('prediction.step', 0.25, 0.1, 1, 0.05, 's'),
    ('prediction.min_speed', 0.7, 0, 3, 0.1, 'm/s'),
    ('prediction.max_range', 45, 10, 80, 1, 'm'),
    ('prediction.max_drawn', 10, 1, 40, 1, ''),
    # planner: Frenet lattice + Hybrid A* fallback
    ('planner.route_len', 50, 20, 80, 1, 'm'),
    ('planner.v_target', 0, 0, 20, 0.5, 'm/s'),
    ('planner.horizon', 5, 2, 8, 0.5, 's'),
    ('planner.d_max', 3, 0.5, 5, 0.25, 'm'),
    ('planner.d_step', 0.5, 0.25, 1.5, 0.25, 'm'),
    ('planner.w_jerk', 0.1, 0, 2, 0.01, ''),
    ('planner.w_offset', 1.0, 0, 5, 0.05, ''),
    ('planner.w_time', 1.0, 0, 5, 0.05, ''),
    ('planner.w_clear', 2.0, 0, 10, 0.1, ''),
    ('planner.margin', 0.3, 0, 1.5, 0.05, 'm'),
    ('planner.inflate', 0.15, 0, 1, 0.05, 'm'),
    ('planner.grid_res', 0.25, 0.15, 0.5, 0.05, 'm'),
    ('planner.z_min', 0.35, 0.1, 1, 0.05, 'm'),
    ('planner.z_max', 2.3, 1.2, 4, 0.1, 'm'),
    ('planner.astar_step', 1.6, 0.5, 4, 0.1, 'm'),
    ('planner.astar_max_steer', 0.5, 0.1, 0.7, 0.02, 'rad'),
    ('planner.astar_pos_tol', 1.0, 0.2, 3, 0.1, 'm'),
    ('planner.astar_yaw_tol', 0.6, 0.1, 1.5, 0.05, 'rad'),
    ('planner.astar_max_expand', 50000, 1000, 200000, 1000, ''),
    ('planner.smooth', 0.4, 0, 1, 0.05, ''),
    ('planner.follow_v', 3, 0.5, 10, 0.5, 'm/s'),
    # risk and kinematic limits
    ('risk.ttc_warn', 4.0, 1, 8, 0.25, 's'),
    ('risk.ttc_danger', 2.0, 0.5, 4, 0.1, 's'),
    ('risk.horizon', 5, 2, 8, 0.5, 's'),
    ('risk.a_max', 2.0, 0.5, 4, 0.1, 'm/s²'),
    ('risk.a_brake', 6.0, 1, 9, 0.25, 'm/s²'),
    ('risk.jerk_max', 6.0, 1, 30, 0.5, 'm/s³'),
    ('risk.steer_max', 0.5, 0.1, 0.7, 0.02, 'rad'),
    # ICP odometry
    ('icp.iters', 30, 5, 80, 1, ''),
    ('icp.d_max', 3, 0.5, 6, 0.1, 'm'),
    ('icp.d_min', 0.5, 0.1, 2, 0.05, 'm'),
    ('icp.huber', 0.1, 0.02, 0.5, 0.01, 'm'),
    ('icp.max_rms', 0.2, 0.05, 0.6, 0.01, 'm'),
    ('icp.min_inlier', 0.2, 0.05, 0.8, 0.01, ''),
    # classical detector (no learning)
    ('classical.h_min', 0.25, 0.1, 0.6, 0.05, 'm'),
    ('classical.ground_dist', 0.15, 0.05, 0.4, 0.01, 'm'),
    ('classical.cluster', 'grid', None, None, None, '', ['grid', 'dbscan']),
    ('classical.eps', 0.3, 0.15, 1.0, 0.05, 'm'),
    ('classical.min_pts', 8, 3, 40, 1, ''),
]


def _spec(t):
    path, d, lo, hi, step, unit = t[:6]
    opts = t[6] if len(t) > 6 else None
    return {"path": path, "group": path.split(".")[0], "def": d, "min": lo, "max": hi, "step": step, "unit": unit, "options": opts,
            "int": opts is None and float(step).is_integer() and isinstance(d, int)}


# names allowed for external detection sources (same rule as EXT_SOURCE in src/core/config.js)
EXT_SOURCE = re.compile(r"^ext[:_-][A-Za-z0-9_.:-]{1,40}$|^(pointpillars|yolo|fusion|detector)[A-Za-z0-9_.:-]{0,40}$")

PARAMS = [_spec(t) for t in SPECS]
GROUPS = list(dict.fromkeys(p["group"] for p in PARAMS))
_BY_PATH = {p["path"]: p for p in PARAMS}


def get_path(obj, path):
    """Value at a dotted path (``"tracking.q.1"``); integer keys also match their string form."""
    o = obj
    for k in path.split("."):
        if not isinstance(o, dict):
            return None
        o = o.get(k, o.get(int(k)) if k.isdigit() else None)
    return o


def set_path(obj, path, val):
    """Sets a dotted path (creates dicts on the way). Keys are strings, as in JSON."""
    ks = path.split(".")
    o = obj
    for k in ks[:-1]:
        if not isinstance(o.get(k), dict):
            o[k] = {}
        o = o[k]
    o[ks[-1]] = val
    return obj


def default_config() -> dict:
    """A fresh config with every default."""
    c = {}
    for p in PARAMS:
        set_path(c, p["path"], p["def"])
    return c


def _clamp(sp, v):
    if sp["path"] == "detection.source" and isinstance(v, str) and v not in sp["options"] and EXT_SOURCE.match(v):
        return v, None  # an external source (frames carry "dets")
    if sp["options"]:
        return (v, None) if v in sp["options"] else (sp["def"], f"{sp['path']}: {v!r} is not one of {', '.join(sp['options'])}")
    try:
        x = float(v)
    except (TypeError, ValueError):
        return sp["def"], f"{sp['path']}: not a number"
    if not math.isfinite(x):
        return sp["def"], f"{sp['path']}: not a number"
    y = min(sp["max"], max(sp["min"], x))
    if sp["int"]:
        y = int(round(y))
    return y, (f"{sp['path']}: {x} outside [{sp['min']}, {sp['max']}]" if y != x else None)


def validate_report(cfg=None):
    """``(config, errors)``: complete valid config (defaults for missing values, clamped values) and the problems found."""
    out, errors = default_config(), []

    def walk(o, pre):
        for k, v in (o or {}).items():
            path = f"{pre}.{k}" if pre else str(k)
            if isinstance(v, dict):
                walk(v, path)
                continue
            sp = _BY_PATH.get(path)
            if sp is None:
                errors.append(f"{path}: unknown parameter")
                continue
            val, err = _clamp(sp, v)
            set_path(out, path, val)
            if err:
                errors.append(err)
    walk(cfg, "")
    return out, errors


def validate(cfg=None, strict: bool = False) -> dict:
    """Complete, clamped config. ``strict=True`` raises ``ValueError`` on any problem instead."""
    out, errors = validate_report(cfg)
    if strict and errors:
        raise ValueError("; ".join(errors))
    return out


PRESETS = {
    "default": {},
    "conservative": {
        "tracking": {"min_hits": 3, "max_misses": 3, "chi2_gate": 9.2},
        "prediction": {"horizon": 4},
        "planner": {"w_clear": 4, "w_offset": 1.5, "margin": 0.6, "inflate": 0.3},
        "risk": {"ttc_warn": 5, "ttc_danger": 2.5, "a_max": 1.5, "jerk_max": 4},
    },
    "responsive": {
        "tracking": {"q": {"1": 4, "2": 3, "3": 3, "4": 3, "5": 2}, "min_hits": 1, "max_misses": 1, "chi2_gate": 18.4},
        "prediction": {"horizon": 2.5},
        "planner": {"w_clear": 1.2, "w_offset": 0.6, "w_time": 1.5, "margin": 0.2},
        "risk": {"ttc_warn": 3, "ttc_danger": 1.5, "a_max": 3, "jerk_max": 10},
    },
}


def preset_config(name: str) -> dict:
    """Validated config of a preset (``default``, ``conservative``, ``responsive``)."""
    if name not in PRESETS:
        raise ValueError(f"unknown preset {name!r}")
    return validate(copy.deepcopy(PRESETS[name]))


def tracker_kwargs(cfg) -> dict:
    """Keyword arguments of :class:`~avsim.realdata.tracking.Tracker` / ``track_sequence``."""
    t = validate(cfg)["tracking"]
    return {"q": {c: float(t["q"][str(c)]) for c in range(1, 6)}, "r": t["r"], "chi2_gate": t["chi2_gate"],
            "min_hits": t["min_hits"], "max_misses": t["max_misses"], "max_age": t["max_age"]}


def icp_kwargs(cfg) -> dict:
    """Keyword arguments of :class:`~avsim.realdata.icp.Odometry` / ``estimate_poses``."""
    i = validate(cfg)["icp"]
    return {"max_rms": i["max_rms"], "min_inlier": i["min_inlier"], "icp": {"iters": i["iters"], "d_max": i["d_max"], "d_min": i["d_min"], "huber": i["huber"]}}


def pipeline_kwargs(cfg) -> dict:
    """Keyword arguments of :func:`~avsim.realdata.perception.run_pipeline`."""
    c = validate(cfg)["classical"]
    return {"h_min": c["h_min"], "cluster": c["cluster"], "ground": {"iters": 100, "dist": c["ground_dist"], "seed": 1, "max_range": 30},
            "grid": {"cell": c["eps"], "min_pts": c["min_pts"]}, "dbscan": {"eps": c["eps"], "min_cluster": c["min_pts"]}}


def frenet_kwargs(cfg) -> dict:
    """Keyword arguments of :func:`~avsim.realdata.planning.frenet_plan` (without grid, obstacles, target speed)."""
    p = validate(cfg)["planner"]
    m, s = p["d_max"], p["d_step"]
    ds, d = [], -m
    while d <= m + 1e-9:
        ds.append(round(d * 1000) / 1000)
        d += s
    if not any(abs(x) < 1e-9 for x in ds):
        ds.append(0.0)
    h = p["horizon"]
    ts = list(dict.fromkeys([max(1, h - 2), max(1, h - 1), h]))
    return {"d_samples": sorted(ds), "t_samples": ts, "horizon": h, "margin": p["margin"],
            "w": {"jerk": p["w_jerk"], "offset": p["w_offset"], "time": p["w_time"], "clear": p["w_clear"]}}


def astar_kwargs(cfg) -> dict:
    """Keyword arguments of :func:`~avsim.realdata.planning.hybrid_astar`."""
    c = validate(cfg)
    p = c["planner"]
    return {"step": p["astar_step"], "max_steer": min(p["astar_max_steer"], c["risk"]["steer_max"]), "pos_tol": p["astar_pos_tol"],
            "yaw_tol": p["astar_yaw_tol"], "max_expand": p["astar_max_expand"], "reverse": False}
