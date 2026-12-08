"""Procedural ONCE-style sequence (twin of ``src/data/synthetic.js``).

Draws the same random numbers in the same order as the JavaScript generator
(:class:`~avsim.realdata.jsrng.JsRng` streams ``"<seed>/scene"`` and
``"<seed>/frame/<k>"``), so one seed gives the same sequence in both languages
up to float rounding. See the JavaScript module for the scene description.
"""
from __future__ import annotations

import json
import math
import os

import numpy as np

from .jsrng import JsRng
from .once import encode_bin, format_labels

__all__ = ["SYNTH_DEFAULTS", "generate_sequence", "write_sequence", "synthetic_calib", "ego_pose_at"]

TAU = 2 * math.pi
SYNTH_DEFAULTS = dict(seed=1, frames=12, dt=1.0, gap_after=-1, gap_seconds=5.0, v=10.0, omega=0.03, n_poles=120, n_buildings=30,
                      n_moving=5, n_parked=4, ground_pts=6000, noise=0.02, range=50.0, lidar_height=1.8, t0ms=1600000000000)


def _wrap_pi(a):
    a = (a + math.pi) % TAU
    if a < 0:
        a += TAU
    return a - math.pi


def _wrap_2pi(a):
    return ((a % TAU) + TAU) % TAU


def _js_round(x):
    return int(math.floor(x + 0.5))


def ego_pose_at(p, t):
    """Ego pose on the circular arc at time t."""
    if abs(p["omega"]) < 1e-9:
        return {"x": p["v"] * t, "y": 0.0, "yaw": 0.0}
    R, a = p["v"] / p["omega"], p["omega"] * t
    return {"x": R * math.sin(a), "y": R * (1 - math.cos(a)), "yaw": a}


def _ctrv(o, t):
    if abs(o["omega"]) < 1e-9:
        return {"x": o["x0"] + o["v"] * t * math.cos(o["yaw0"]), "y": o["y0"] + o["v"] * t * math.sin(o["yaw0"]), "yaw": o["yaw0"]}
    yaw = o["yaw0"] + o["omega"] * t
    return {"x": o["x0"] + o["v"] / o["omega"] * (math.sin(yaw) - math.sin(o["yaw0"])),
            "y": o["y0"] + o["v"] / o["omega"] * (math.cos(o["yaw0"]) - math.cos(yaw)), "yaw": yaw}


def build_scene(p):
    """Poles, buildings and objects (same draws as JavaScript ``buildScene``)."""
    rng = JsRng(f"{p['seed']}/scene")
    T = (p["frames"] - 1) * p["dt"] + (p["gap_seconds"] if p["gap_after"] >= 0 else 0)
    L = p["v"] * T

    def along(s, lat):
        e = ego_pose_at(p, s / p["v"])
        return {"x": e["x"] - math.sin(e["yaw"]) * lat, "y": e["y"] + math.cos(e["yaw"]) * lat, "yaw": e["yaw"]}

    poles = []
    for _ in range(p["n_poles"]):
        u = rng.uniforms(5)
        side = -1 if u[1] < 0.5 else 1
        c = along(u[0] * (L + 40) - 20, side * (9 + u[2] * 16))
        poles.append({"x": c["x"], "y": c["y"], "r": 0.15 + 0.1 * u[3], "h": 3 + 3 * u[4]})
    buildings = []
    for _ in range(p["n_buildings"]):
        u = rng.uniforms(7)
        side = -1 if u[1] < 0.5 else 1
        ln, wd = 4 + 8 * u[3], 3 + 6 * u[4]
        c = along(u[0] * (L + 60) - 30, side * (13 + wd / 2 + u[2] * 12))
        buildings.append({"x": c["x"], "y": c["y"], "len": ln, "wid": wd, "yaw": c["yaw"] + (u[5] - 0.5), "hgt": 4 + 6 * u[6]})
    movers = []
    for i in range(p["n_moving"]):
        u = rng.uniforms(7)
        kind = i % 5
        cls, ln, wd, hg, v, lat = 1, 4.2 + 0.6 * u[4], 1.8, 1.5, 5 + 8 * u[2], (-3.5 if u[1] < 0.5 else 3.5)
        if kind == 3:
            cls, ln, wd, hg, v, lat = 4, 1.8, 0.6, 1.7, 3 + 2 * u[2], -5.0
        if kind == 4:
            cls, ln, wd, hg, v, lat = 5, 0.6, 0.6, 1.7, 1 + 0.6 * u[2], -6.5
        c = along(u[0] * L * 0.8, lat)
        d = math.pi if (lat > 0 and cls == 1) else 0.0
        curv = 0.0 if abs(p["omega"]) < 1e-9 else 1 / (p["v"] / p["omega"] - lat)
        movers.append({"id": i + 1, "cls": cls, "len": ln, "wid": wd, "hgt": hg, "x0": c["x"], "y0": c["y"], "yaw0": _wrap_pi(c["yaw"] + d),
                       "v": v, "omega": (-1 if d else 1) * v * curv + (u[3] - 0.5) * 0.01, "moving": True})
    for i in range(p["n_parked"]):
        u = rng.uniforms(3)
        side = -1 if u[1] < 0.5 else 1
        c = along(u[0] * L, side * 6.2)
        movers.append({"id": 101 + i, "cls": 1, "len": 4.0 + 0.8 * u[2], "wid": 1.8, "hgt": 1.5, "x0": c["x"], "y0": c["y"], "yaw0": c["yaw"],
                       "v": 0.0, "omega": 0.0, "moving": False})
    return {"poles": poles, "buildings": buildings, "movers": movers}


def synthetic_calib():
    """Calibration of the synthetic rig (cam01 wide front, cam03 narrow front, cam05 left)."""
    def from_axes(xc, yc, zc, t):
        return [[xc[0], yc[0], zc[0], t[0]], [xc[1], yc[1], zc[1], t[1]], [xc[2], yc[2], zc[2], t[2]], [0, 0, 0, 1]]

    def front(t):
        return from_axes([-1, 0, 0], [0, 0, -1], [0, -1, 0], t)

    def left(t):
        return from_axes([0, -1, 0], [0, 0, -1], [1, 0, 0], t)

    return {
        "meta_info": {"generator": "av-sim synthetic", "image_size": [1920, 1020], "point_feature_num": 4},
        "calib": {
            "cam01": {"cam_intrinsic": [[1000, 0, 960], [0, 1000, 510], [0, 0, 1]], "cam_to_velo": front([0.1, -0.4, -0.3]), "distortion": [-0.3, 0.1, 0.0003, -0.0004, -0.015]},
            "cam03": {"cam_intrinsic": [[1900, 0, 959.5], [0, 1900, 509.5], [0, 0, 1]], "cam_to_velo": front([0.0, -0.45, -0.3]), "distortion": [-0.55, 0.4, 0.007, 0.0003, 0]},
            "cam05": {"cam_intrinsic": [[960, 0, 940], [0, 960, 530], [0, 0, 1]], "cam_to_velo": left([0.9, -1.2, -1.0]), "distortion": [-0.32, 0.11, 0.0, 0.0, -0.02]},
        },
        "note": {"image_size": [1920, 1020]},
    }


def generate_sequence(prefix: str = "synthetic/sequence_01", labels_dir: str = "inside", **opts):
    """Generate the sequence in memory.

    Args:
        prefix: Sequence path prefix.
        labels_dir: ``"inside"`` (``<seq>/labels``) or ``"sibling"`` (``Labels/<name>`` next to the data folder).
        **opts: Overrides of :data:`SYNTH_DEFAULTS` (snake_case).

    Returns:
        ``{"files": {path: bytes|str}, "truth": {"poses", "objects", "stamps"}, "params"}``.
    """
    p = dict(SYNTH_DEFAULTS)
    p.update(opts)
    name = prefix.split("/")[-1]
    label_root = "/".join([x for x in prefix.split("/")[:-2] + ["Labels", name] if x]) if labels_dir == "sibling" else prefix + "/labels"
    scene = build_scene(p)
    files = {prefix + "/calib.json": json.dumps(synthetic_calib(), indent=1)}
    truth = {"poses": [], "objects": [], "stamps": []}
    h, rng_max = p["lidar_height"], p["range"]
    for k in range(p["frames"]):
        t = k * p["dt"] + (p["gap_seconds"] if (p["gap_after"] >= 0 and k > p["gap_after"]) else 0)
        ms = p["t0ms"] + _js_round(t * 1000)
        ego = ego_pose_at(p, t)
        rng = JsRng(f"{p['seed']}/frame/{k}")
        W = []
        G = p["ground_pts"]
        u, g = rng.uniforms(2 * G), rng.gaussians(G, p["noise"])
        r = 3 * np.power(rng_max / 3, u[0::2])
        a = TAU * u[1::2]
        W.append(np.stack([ego["x"] + r * np.cos(a), ego["y"] + r * np.sin(a), g], 1))
        for q in scene["poles"]:
            d = math.hypot(q["x"] - ego["x"], q["y"] - ego["y"])
            if d > rng_max:
                continue
            m = max(6, min(80, _js_round(600 / max(d, 1))))
            u, g = rng.uniforms(2 * m), rng.gaussians(3 * m, p["noise"])
            face = math.atan2(ego["y"] - q["y"], ego["x"] - q["x"])
            phi = face + (u[0::2] - 0.5) * math.pi
            W.append(np.stack([q["x"] + q["r"] * np.cos(phi) + g[0::3], q["y"] + q["r"] * np.sin(phi) + g[1::3], u[1::2] * q["h"] + g[2::3]], 1))

        def box_faces(b, with_top):
            d = math.hypot(b["x"] - ego["x"], b["y"] - ego["y"])
            if d > rng_max + max(b["len"], b["wid"]):
                return
            c, s = math.cos(b["yaw"]), math.sin(b["yaw"])
            for nu, nv, off, flen in ((1, 0, b["len"] / 2, b["wid"]), (-1, 0, b["len"] / 2, b["wid"]), (0, 1, b["wid"] / 2, b["len"]), (0, -1, b["wid"] / 2, b["len"])):
                nx, ny = c * nu - s * nv, s * nu + c * nv
                fx, fy = b["x"] + nx * off, b["y"] + ny * off
                if nx * (ego["x"] - fx) + ny * (ego["y"] - fy) <= 0:
                    continue
                df = max(1.0, math.hypot(fx - ego["x"], fy - ego["y"]))
                m = max(8, min(400, _js_round(flen * b["hgt"] * 120 / df)))
                u, g = rng.uniforms(2 * m), rng.gaussians(3 * m, p["noise"])
                tx, ty = -ny, nx
                al = (u[0::2] - 0.5) * flen
                W.append(np.stack([fx + tx * al + g[0::3], fy + ty * al + g[1::3], u[1::2] * b["hgt"] + g[2::3]], 1))
            if with_top:
                m = max(8, min(300, _js_round(b["len"] * b["wid"] * 60 / max(1.0, d))))
                u, g = rng.uniforms(2 * m), rng.gaussians(3 * m, p["noise"])
                aa, ee = (u[0::2] - 0.5) * b["len"], (u[1::2] - 0.5) * b["wid"]
                W.append(np.stack([b["x"] + c * aa - s * ee + g[0::3], b["y"] + s * aa + c * ee + g[1::3], b["hgt"] + g[2::3]], 1))

        for b in scene["buildings"]:
            box_faces(b, False)
        objs = []
        ce, se = math.cos(ego["yaw"]), math.sin(ego["yaw"])
        for o in scene["movers"]:
            q = _ctrv(o, t)
            box_faces({"x": q["x"], "y": q["y"], "yaw": q["yaw"], "len": o["len"], "wid": o["wid"], "hgt": o["hgt"]}, True)
            dx, dy = q["x"] - ego["x"], q["y"] - ego["y"]
            vb = {"id": o["id"], "cls": o["cls"], "x": ce * dx + se * dy, "y": -se * dx + ce * dy, "z": o["hgt"] / 2 - h, "len": o["len"], "wid": o["wid"],
                  "hgt": o["hgt"], "yaw": _wrap_pi(q["yaw"] - ego["yaw"]),
                  "world": {"x": q["x"], "y": q["y"], "yaw": q["yaw"], "vx": o["v"] * math.cos(q["yaw"]), "vy": o["v"] * math.sin(q["yaw"]), "omega": o["omega"]}}
            if math.hypot(vb["x"], vb["y"]) <= rng_max:
                objs.append(vb)
        Wa = np.concatenate(W, 0)
        dx, dy = Wa[:, 0] - ego["x"], Wa[:, 1] - ego["y"]
        x, y = ce * dx + se * dy, -se * dx + ce * dy
        keep = x * x + y * y <= rng_max * rng_max
        veh = np.stack([x[keep], y[keep], Wa[keep, 2] - h], 1)
        inten = rng.uniforms(len(veh))
        xyz_s = np.stack([veh[:, 1], -veh[:, 0], veh[:, 2]], 1).astype(np.float32)
        files[f"{prefix}/lidar/{ms}.bin"] = encode_bin(xyz_s, inten.astype(np.float32))
        files[f"{label_root}/{ms}.txt"] = format_labels([{"x": b["y"], "y": -b["x"], "z": b["z"], "len": b["len"], "wid": b["wid"], "hgt": b["hgt"],
                                                          "yaw": _wrap_2pi(b["yaw"] - math.pi / 2), "cls": b["cls"]} for b in objs])
        truth["poses"].append(dict(ego, t=t))
        truth["objects"].append(objs)
        truth["stamps"].append(ms)
    return {"files": files, "truth": truth, "params": p}


def write_sequence(out_dir: str, **kw):
    """Generate and write the files under ``out_dir``; returns the generator result."""
    g = generate_sequence(**kw)
    for rel, data in g["files"].items():
        path = os.path.join(out_dir, *rel.split("/"))
        os.makedirs(os.path.dirname(path), exist_ok=True)
        with open(path, "wb" if isinstance(data, (bytes, bytearray)) else "w", **({} if isinstance(data, (bytes, bytearray)) else {"encoding": "utf-8"})) as f:
            f.write(data)
    return g
