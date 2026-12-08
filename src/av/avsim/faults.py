"""Sensor faults and calibration errors (Python twin of ``src/core/faults.js``).

Same configuration (JSON-compatible dict with camelCase keys, see :func:`default_faults`),
same random streams (mulberry32 ``"<seed>/<frame ms>/<effect>"``, one full block of draws
per effect), same formulas, so the same seed gives the same points in Python and in the
browser (up to the last bit of ``exp``/``atan2``, which may flip a point lying exactly on a
threshold; tests allow a handful of such points in 10^5).

Weather is a teaching model, not a calibrated one: fog extinction ``alpha = 3.912 / visibility``
(Koschmieder), rain ``alpha = 0.0005 * rate**0.6`` (mm/h); a return survives with probability
``min(1, exp(-2 alpha r) * (1 + reflectivity))`` and its intensity is multiplied by ``exp(-2 alpha r)``.
Points are in the vehicle frame (x forward, y left, z up, origin at the LiDAR).

Example::

    from avsim import faults
    from avsim import realdata as rd
    seq = rd.load_sequence("/path/to/sequences")
    f = faults.apply_lidar_faults(seq.frame(0), faults.preset("fog"), seed=1)
    print(f["n"], f["faults"])
"""
from __future__ import annotations

import copy
import math

import numpy as np

from .realdata.jsrng import JsRng, _js_str

__all__ = ["default_faults", "PRESETS", "PRESET_ORDER", "normalize_faults", "preset", "extinction", "ghost_spec",
           "lidar_active", "apply_lidar_faults", "extrinsic_delta_matrix", "ego_motion_matrix", "transform_points",
           "image_index_for_offset", "camera_faults", "describe_faults"]

_DEG = math.pi / 180


def default_faults() -> dict:
    """Neutral configuration (no fault); a fresh dict."""
    return {
        "weather": {"fogVisibility": 0, "rainRate": 0, "ghosts": 1},
        "lidar": {"dropout": 0, "beamDropout": 0, "beams": 40, "elevMin": -25, "elevMax": 15, "sectorStart": 0, "sectorWidth": 0,
                  "intensityScale": 1, "noise": 0, "intensityMax": 0},
        "camera": {"dead": [], "blank": "black"},
        "calib": {"camera": "cam01", "dx": 0, "dy": 0, "dz": 0, "roll": 0, "pitch": 0, "yaw": 0},
        "timing": {"offsetMs": 0, "mode": "nearest"},
    }


PRESETS = {
    "clear": {},
    "fog": {"weather": {"fogVisibility": 150}},
    "heavy_rain": {"weather": {"rainRate": 50}, "lidar": {"dropout": 0.05}},
    "bad_calib_2deg": {"calib": {"camera": "cam01", "yaw": 2}},
    "dead_front_camera": {"camera": {"dead": ["cam01"]}},
}
PRESET_ORDER = ["clear", "fog", "heavy_rain", "bad_calib_2deg", "dead_front_camera"]


def normalize_faults(cfg=None) -> dict:
    """Deep-merge a partial configuration (or a preset name) over :func:`default_faults`."""
    if isinstance(cfg, str):
        if cfg not in PRESETS:
            raise KeyError(f"unknown fault preset {cfg!r}")
        cfg = PRESETS[cfg]
    d = default_faults()
    for g, over in (cfg or {}).items():
        if g in d and isinstance(over, dict):
            for k, v in over.items():
                if v is not None:
                    d[g][k] = copy.copy(v)
    return d


def preset(name: str) -> dict:
    """Complete configuration of a preset."""
    return normalize_faults(name)


def _js_round(x: float) -> int:
    return int(math.floor(x + 0.5))


def extinction(weather) -> float:
    """Extinction coefficient (1/m)."""
    v = weather.get("fogVisibility", 0) or 0
    r = weather.get("rainRate", 0) or 0
    return (3.912 / v if v > 0 else 0.0) + (0.0005 * math.pow(r, 0.6) if r > 0 else 0.0)


def ghost_spec(weather) -> dict:
    """Spurious near-range returns per frame: ``{count, rMin, rMax}``."""
    scale = weather.get("ghosts", 1)
    v = weather.get("fogVisibility", 0) or 0
    r = weather.get("rainRate", 0) or 0
    count, r_max = 0, 8
    if v > 0:
        count += _js_round(1500 * min(1, max(0, (400 - v) / 400)))
    if r > 0:
        count += _js_round(20 * r)
        r_max = 15
    return {"count": max(0, _js_round(count * scale)), "rMin": 1.5, "rMax": r_max}


def lidar_active(c) -> bool:
    """True when the (complete) configuration changes LiDAR points."""
    li, w = c["lidar"], c["weather"]
    return (w["fogVisibility"] > 0 or w["rainRate"] > 0 or li["dropout"] > 0 or li["beamDropout"] > 0 or li["sectorWidth"] > 0
            or li["intensityScale"] != 1 or li["noise"] > 0)


def apply_lidar_faults(frame, cfg=None, seed=1) -> dict:
    """Apply the LiDAR faults to one frame.

    Args:
        frame: ``{"xyz": (n, 3) float32, "intensity": (n,), "ms": int, ...}`` (other keys are copied).
        cfg: Partial configuration or preset name.
        seed: Seed; the frame's ``ms`` is mixed in.

    Returns:
        New frame dict with ``xyz`` (m, 3) float32, ``intensity`` float32, ``n``, ``ghost`` (uint8, 1 = spurious),
        ``src`` (int32 source index, -1 for ghosts) and ``faults`` ``{input, dropped, ghosts, alpha}``.
    """
    c = normalize_faults(cfg)
    L = c["lidar"]
    xyz = np.asarray(frame["xyz"], np.float32).reshape(-1, 3)
    n = len(xyz)
    inten = frame.get("intensity")
    inten = np.zeros(n) if inten is None else np.asarray(inten, np.float32).astype(np.float64)
    alpha = extinction(c["weather"])
    ms = frame.get("ms", 0)
    key = f"{_js_str(seed)}/{_js_str(ms if ms is not None else 0)}"
    x, y, z = (xyz[:, k].astype(np.float64) for k in range(3))
    keep = np.ones(n, bool)
    if L["dropout"] > 0:
        keep &= ~(JsRng(f"{key}/drop").uniforms(n) < L["dropout"])
    u_wx = JsRng(f"{key}/weather").uniforms(n) if alpha > 0 else None
    sigma = L["noise"] + (0.02 + 0.5 * alpha if alpha > 0 else 0.0)
    g = JsRng(f"{key}/noise").gaussians(n) if sigma > 0 else None
    rh = np.sqrt(x * x + y * y)
    if L["beamDropout"] > 0:
        u = JsRng(f"{key}/beams").uniforms(int(L["beams"]))
        dead = u < L["beamDropout"]
        el = np.arctan2(z, rh) / _DEG
        b = np.floor(((el - L["elevMin"]) / (L["elevMax"] - L["elevMin"])) * L["beams"]).astype(np.int64)
        b = np.clip(b, 0, int(L["beams"]) - 1)
        keep &= ~dead[b]
    if L["sectorWidth"] > 0:
        az = np.arctan2(y, x) / _DEG - L["sectorStart"]
        az = np.fmod(np.fmod(az, 360.0) + 360.0, 360.0)
        keep &= ~(az < L["sectorWidth"])
    imax = L["intensityMax"]
    if not imax > 0:
        imax = float(inten.max()) if n else 0.0
    if not imax > 0:
        imax = 1.0
    r = np.sqrt(rh * rh + z * z)
    it = inten.copy()
    if u_wx is not None:
        att = np.exp(-2 * alpha * r)
        refl = np.minimum(1.0, np.maximum(0.0, it / imax))
        keep &= u_wx < np.minimum(1.0, att * (1 + refl))
        it = it * att
    if g is not None:
        ok = r > 1e-6
        s = np.ones(n)
        s[ok] = (r[ok] + g[ok] * sigma * (1 + r[ok] / 40)) / r[ok]
        x, y, z = x * s, y * s, z * s
    idx = np.nonzero(keep)[0]
    out_xyz = np.stack([x[idx], y[idx], z[idx]], 1)
    out_i = it[idx] * L["intensityScale"]
    gs = ghost_spec(c["weather"]) if alpha > 0 else {"count": 0, "rMin": 1.5, "rMax": 8}
    G = gs["count"]
    ghost = np.zeros(len(idx) + G, np.uint8)
    src = np.concatenate([idx.astype(np.int32), -np.ones(G, np.int32)])
    if G > 0:
        u = JsRng(f"{key}/ghosts").uniforms(4 * G).reshape(G, 4)
        gr = gs["rMin"] + (gs["rMax"] - gs["rMin"]) * u[:, 0] * u[:, 0]
        gaz = 2 * np.pi * u[:, 1]
        gel = (-15 + 20 * u[:, 2]) * _DEG
        grh = gr * np.cos(gel)
        gxyz = np.stack([grh * np.cos(gaz), grh * np.sin(gaz), gr * np.sin(gel)], 1)
        gi = 0.1 * imax * u[:, 3] * L["intensityScale"]
        out_xyz = np.concatenate([out_xyz, gxyz])
        out_i = np.concatenate([out_i, gi])
        ghost[len(idx):] = 1
    out = dict(frame)
    out.update(xyz=out_xyz.astype(np.float32), intensity=out_i.astype(np.float32), n=int(len(out_xyz)), ghost=ghost, src=src,
               faults={"input": n, "dropped": int(n - len(idx)), "ghosts": G, "alpha": alpha})
    return out


def _rx(a):
    c, s = math.cos(a), math.sin(a)
    return np.array([[1, 0, 0], [0, c, -s], [0, s, c]])


def _ry(a):
    c, s = math.cos(a), math.sin(a)
    return np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]])


def _rz(a):
    c, s = math.cos(a), math.sin(a)
    return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])


def extrinsic_delta_matrix(d=None):
    """4x4 extrinsic error applied to points in the camera frame (x right, y down, z forward), or None.

    ``yaw`` (deg) about camera y (positive moves points right in the image), ``pitch`` about x (positive moves points down),
    ``roll`` about the optical axis; ``R = Rz(roll) Rx(-pitch) Ry(yaw)``; then ``dx, dy, dz`` (m). Pass it to
    :func:`avsim.realdata.make_camera` as ``extrinsic_delta``.
    """
    d = d or {}
    dx, dy, dz = d.get("dx", 0) or 0, d.get("dy", 0) or 0, d.get("dz", 0) or 0
    roll, pitch, yaw = d.get("roll", 0) or 0, d.get("pitch", 0) or 0, d.get("yaw", 0) or 0
    if not any((dx, dy, dz, roll, pitch, yaw)):
        return None
    R = _rz(roll * _DEG) @ (_rx(-pitch * _DEG) @ _ry(yaw * _DEG))
    T = np.eye(4)
    T[:3, :3] = R
    T[:3, 3] = [dx, dy, dz]
    return T


def ego_motion_matrix(ego, dt: float):
    """Rigid motion bringing vehicle-frame points from t to t + dt (see the JavaScript doc)."""
    vx = ego.get("vx", ego.get("v", 0)) or 0
    vy = ego.get("vy", 0) or 0
    w = ego.get("omega", 0) or 0
    th = w * dt
    if abs(w) < 1e-9:
        dx, dy = vx * dt, vy * dt
    else:
        s, c = math.sin(th) / w, (1 - math.cos(th)) / w
        dx, dy = vx * s - vy * c, vx * c + vy * s
    ct, st = math.cos(-th), math.sin(-th)
    return np.array([[ct, -st, 0, -(ct * dx - st * dy)], [st, ct, 0, -(st * dx + ct * dy)], [0, 0, 1, 0], [0, 0, 0, 1.0]])


def transform_points(xyz, T):
    """Apply a 4x4 transform to (n, 3) points."""
    p = np.asarray(xyz, np.float64).reshape(-1, 3)
    return (p @ np.asarray(T)[:3, :3].T + np.asarray(T)[:3, 3]).astype(np.float32)


def image_index_for_offset(stamps_ms, lidar_ms, offset_ms) -> int:
    """Index of the image closest to ``lidar_ms + offset_ms`` (-1 when empty)."""
    if len(stamps_ms) == 0:
        return -1
    return int(np.argmin(np.abs(np.asarray(stamps_ms, np.float64) - (lidar_ms + offset_ms))))


def camera_faults(cfg=None) -> dict:
    """Camera view of a configuration: ``{dead, blank, extrinsic: {camera: 4x4} , offset_ms, time_mode, active}``."""
    c = normalize_faults(cfg)
    M = extrinsic_delta_matrix(c["calib"])
    dead = list(c["camera"].get("dead") or [])
    return {"dead": dead, "blank": c["camera"].get("blank") or "black", "extrinsic": ({c["calib"]["camera"]: M} if M is not None else {}),
            "offset_ms": c["timing"].get("offsetMs") or 0, "time_mode": "extrapolate" if c["timing"].get("mode") == "extrapolate" else "nearest",
            "active": bool(dead or M is not None or c["timing"].get("offsetMs"))}


def describe_faults(cfg=None, lang: str = "en") -> list:
    """Short description of the active faults (English, or ``lang="vi"``); ``["No faults"]`` when none."""
    c = normalize_faults(cfg)
    vi = lang == "vi"

    def r(x, d=1):
        s = f"{float(x):.{d}f}"
        if "." in s:
            s = s.rstrip("0").rstrip(".")
        return s.replace(".", ",") if vi else s

    w, li, k, tm = c["weather"], c["lidar"], c["calib"], c["timing"]
    out = []
    if w["fogVisibility"] > 0:
        out.append((f"sương mù (tầm nhìn {r(w['fogVisibility'], 0)} m)" if vi else f"fog (visibility {r(w['fogVisibility'], 0)} m)"))
    if w["rainRate"] > 0:
        out.append((f"mưa ({r(w['rainRate'])} mm/h)" if vi else f"rain ({r(w['rainRate'])} mm/h)"))
    g = ghost_spec(w)["count"] if extinction(w) > 0 else 0
    if g:
        out.append(f"{g} điểm ma" if vi else f"{g} ghost returns")
    if li["dropout"] > 0:
        out.append(f"mất {r(li['dropout'] * 100)}% điểm" if vi else f"{r(li['dropout'] * 100)}% points dropped")
    if li["beamDropout"] > 0:
        out.append(f"hỏng {r(li['beamDropout'] * 100)}% tia" if vi else f"{r(li['beamDropout'] * 100)}% beams dead")
    if li["sectorWidth"] > 0:
        a, b = r(li["sectorStart"], 0), r(li["sectorStart"] + li["sectorWidth"], 0)
        out.append(f"che khuất góc {a}-{b} độ" if vi else f"sector {a}-{b} deg blacked out")
    if li["intensityScale"] != 1:
        out.append(f"cường độ x{r(li['intensityScale'], 2)}" if vi else f"intensity x{r(li['intensityScale'], 2)}")
    if li["noise"] > 0:
        out.append(f"nhiễu tầm +{r(li['noise'], 2)} m" if vi else f"range noise +{r(li['noise'], 2)} m")
    if c["camera"]["dead"]:
        out.append(("tắt camera: " if vi else "camera off: ") + ", ".join(c["camera"]["dead"]))
    parts = []
    for key, unit in (("dx", "m"), ("dy", "m"), ("dz", "m"), ("roll", "deg"), ("pitch", "deg"), ("yaw", "deg")):
        if k[key]:
            parts.append(f"{key} {'+' if k[key] > 0 else ''}{r(k[key], 2)} {unit}")
    if parts:
        out.append((f"sai extrinsic {k['camera']}: " if vi else f"extrinsic error on {k['camera']}: ") + ", ".join(parts))
    if tm["offsetMs"]:
        late = tm["offsetMs"] > 0
        mode = ("bù chuyển động xe" if vi else "ego motion") if tm["mode"] == "extrapolate" else ("ảnh gần nhất" if vi else "nearest image")
        v = r(abs(tm["offsetMs"]), 0)
        out.append(f"camera {'trễ' if late else 'sớm'} {v} ms ({mode})" if vi else f"camera {v} ms {'late' if late else 'early'} ({mode})")
    return out or (["Không có lỗi"] if vi else ["No faults"])
