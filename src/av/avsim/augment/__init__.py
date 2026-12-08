"""Hazard scenario augmentation of ONCE-style sequences.

The implementation is JavaScript (``src/augment``): it inserts a procedural
actor (pedestrian, car, cyclist) into the LiDAR sweeps and the camera images of
any sequence, with exact labels, and writes a NEW sequence folder. This module
calls ``scripts/augment-export.mjs`` through ``node``.

    from avsim import augment
    info = augment.run("Data/sequence_02", "out/seq_ped", "pedestrian_cross",
                       seed=1, start_frame=26, ttc=2.0, no_images=True)
    info["ttc_achieved_s"], info["frames"][0]["box"]

The source folder is only read. If it looks like private data (a path segment contains
``private``, ``restricted`` or ``confidential``, or ``private=True``), the output must not be shared.
"""

from __future__ import annotations

import json
import os
import subprocess

from ..synth import find_node

__all__ = ["SCENARIOS", "run", "load", "inserted_boxes"]

#: Scenario ids understood by the generator.
SCENARIOS = ("pedestrian_cross", "pedestrian_dart", "cut_in", "sudden_lane_change", "lead_brake", "cyclist_weave", "stalled_vehicle")

_REPO = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", ".."))
_SCRIPT = os.path.join(_REPO, "scripts", "augment-export.mjs")


def run(src: str, out: str, scenario: str, seed: int = 1, start_frame=None, ttc: float = 2.0, params: dict | None = None,
        no_images: bool = False, frames: tuple | None = None, private: bool = False, cams=None, axes: str | None = None,
        node: str | None = None, chrome: str | None = None, timeout: float | None = None) -> dict:
    """Insert a hazard actor into a sequence and write the augmented sequence to ``out``.

    Args:
        src: Source sequence folder (``calib.json``, ``lidar/``, ``cameras/``); never modified.
        out: New sequence folder (must not be the source or inside it).
        scenario: One of :data:`SCENARIOS`.
        seed: Random seed (same seed gives byte-identical ``.bin`` and label files).
        start_frame: Frame index where the time to collision equals ``ttc``; ``"auto"`` picks the
            best frame by LiDAR visibility; ``None`` uses the middle of the range.
        ttc: Target time to collision at the start frame (s).
        params: Scenario parameters (speed, side, class, laneWidth, closing, decel, ...).
        no_images: Skip camera images (LiDAR, labels and poses only; much faster, no Chrome needed).
        frames: ``(a, b)`` inclusive frame range to process and write.
        private: Treat the source as private data (also detected from the path).
        cams: Camera ids to composite (others are copied).
        axes: ``"once"``, ``"kitti"`` or ``"auto"``.
        node: ``node`` executable.
        chrome: Chrome executable for the JPEG codec.
        timeout: Seconds before giving up.

    Returns:
        The contents of ``out/augment.json`` (scenario, TTC achieved, per-frame boxes, warnings).
    """
    exe = find_node(node)
    if exe is None:
        raise FileNotFoundError("node not found; install Node.js 18+ or pass node=...")
    if scenario not in SCENARIOS:
        raise ValueError(f"unknown scenario {scenario!r}; known: {', '.join(SCENARIOS)}")
    cmd = [exe, _SCRIPT, "--src", os.path.abspath(src), "--out", os.path.abspath(out), "--scenario", scenario,
           "--seed", str(int(seed)), "--ttc", repr(float(ttc)), "--quiet"]
    if start_frame is not None:
        cmd += ["--start-frame", str(start_frame)]
    if params:
        cmd += ["--params", json.dumps(params)]
    if frames:
        cmd += ["--frames", f"{int(frames[0])}:{int(frames[1])}"]
    if no_images:
        cmd.append("--no-images")
    if private:
        cmd.append("--private")
    if cams:
        cmd += ["--cams", ",".join(cams) if not isinstance(cams, str) else cams]
    if axes:
        cmd += ["--axes", axes]
    if chrome:
        cmd += ["--chrome", chrome]
    res = subprocess.run(cmd, cwd=_REPO, capture_output=True, text=True, timeout=timeout)
    if res.returncode != 0:
        raise RuntimeError(f"augment export failed ({res.returncode}): {(res.stderr or res.stdout).strip()}")
    return load(out)


def load(out: str) -> dict:
    """Read ``augment.json`` of an augmented sequence folder."""
    with open(os.path.join(out, "augment.json"), encoding="utf-8") as fh:
        return json.load(fh)


def inserted_boxes(out: str, ms: int) -> list:
    """Boxes of the inserted actors in one frame, from ``labels_tracks/<ms>.json``.

    Each entry is the track record (``track_id``, ``class``, ``box`` = x, y, z, l, w, h, yaw in the
    sensor frame, ``num_points``, ``visibility``, ``ttc_s``).
    """
    path = os.path.join(out, "labels_tracks", f"{int(ms)}.json")
    if not os.path.isfile(path):
        return []
    with open(path, encoding="utf-8") as fh:
        return [o for o in json.load(fh).get("objects", []) if o.get("inserted")]
