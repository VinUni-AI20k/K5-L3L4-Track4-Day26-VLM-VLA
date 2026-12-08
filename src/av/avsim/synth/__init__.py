"""Synthetic ONCE-style sequences from the av-sim synthetic world.

The generator itself is JavaScript (``src/synth``) so that Node and the browser
give byte-identical files; :func:`generate` calls it through ``node``.
:func:`load` opens a generated folder with :mod:`avsim.realdata` and adds what
only synthetic data has: true ego poses, track ids and velocities.

    from avsim import synth
    path = synth.generate("out", seed=1, scenario="urban", frames=20)
    seq = synth.load(path)
    f = seq.frame(0)
    f["labels"][0]["track_id"], f["pose"]["T_world_sensor"]

Folder layout (see ``docs/synthetic.md``)::

    sequence_01/calib.json  lidar/<ms>.bin  labels/<ms>.txt  labels_tracks/<ms>.json
               cameras/camNN/<ms>.jpg  poses.json  meta.json
"""

from __future__ import annotations

import json
import math
import os
import shutil
import subprocess

import numpy as np

from ..realdata.discover import Sequence, discover_sequences, list_files

__all__ = ["SCENARIOS", "SyntheticSequence", "load", "generate", "find_node"]

#: Scenario presets of the generator.
SCENARIOS = ("urban", "highway-cut-in", "crossing", "mixed")

_REPO = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", ".."))
_SCRIPT = os.path.join(_REPO, "scripts", "synth-export.mjs")


def _read_json(path, default=None):
    if not os.path.isfile(path):
        return default
    with open(path, encoding="utf-8") as fh:
        return json.load(fh)


class SyntheticSequence(Sequence):
    """A :class:`avsim.realdata.Sequence` with ground-truth extras.

    Attributes:
        poses: ``{ms: pose}`` from ``poses.json`` (``x, y, yaw`` in the world
            frame, ``T_world_sensor`` as a 4x4 array).
        meta: Contents of ``meta.json`` (configuration, events, counts).
    """

    def __init__(self, folder: str, info: dict, axes="auto", cache: int = 20):
        super().__init__(folder, info, axes=axes, cache=cache)
        self.root = os.path.join(folder, info["root"]) if info.get("root") else folder
        self.meta = _read_json(os.path.join(self.root, "meta.json"), {}) or {}
        poses = _read_json(os.path.join(self.root, "poses.json"), {}) or {}
        self.poses = {}
        for p in poses.get("frames", []):
            q = dict(p)
            q["T_world_sensor"] = np.asarray(p["T_world_sensor"], dtype=np.float64)
            self.poses[int(p["ms"])] = q

    def _load_uncached(self, i: int):
        f = super()._load_uncached(i)
        f = dict(f)
        f["pose"] = self.poses.get(int(f["ms"]))
        tracks = _read_json(os.path.join(self.root, "labels_tracks", f"{f['ms']}.json"))
        if tracks is not None:
            c, s = math.cos(self.axes["yaw"]), math.sin(self.axes["yaw"])
            objs = tracks.get("objects", [])
            labels = []
            for b, o in zip(f["labels"], objs):
                b = dict(b)
                vx, vy = o["velocity"]
                b.update(track_id=o["track_id"], name=o["name"], num_points=o["num_points"],
                         behaviour=o.get("behaviour"), parked=bool(o.get("parked")),
                         vx=c * vx - s * vy, vy=s * vx + c * vy)
                labels.append(b)
            f["labels"] = labels
        return f

    def frame(self, i: int) -> dict:
        """Frame ``i`` in the vehicle frame, plus ``pose`` and per-label ``track_id``, ``vx``, ``vy``,
        ``num_points``, ``behaviour``, ``parked``."""
        return self._load(int(i))

    def world_points(self, i: int) -> np.ndarray:
        """LiDAR points of frame ``i`` in the world frame, (n, 3) float64 (true pose)."""
        f = self.frame(i)
        raw = f["xyz"].astype(np.float64)
        # Back to sensor axes, then the true sensor pose.
        c, s = math.cos(-self.axes["yaw"]), math.sin(-self.axes["yaw"])
        sx = c * raw[:, 0] - s * raw[:, 1]
        sy = s * raw[:, 0] + c * raw[:, 1]
        T = f["pose"]["T_world_sensor"]
        p = np.stack([sx, sy, raw[:, 2], np.ones(len(raw))], axis=1)
        return (p @ T.T)[:, :3]


def load(folder: str, which=0, axes="auto", cache: int = 20) -> SyntheticSequence:
    """Open a generated sequence (or the ``which``-th one under ``folder``).

    Args:
        folder: Sequence folder or a parent of several.
        which: Index or name (``"sequence_01"``).
        axes: ``"auto"`` (from calib, gives ``once``), ``"once"``, ``"kitti"`` or ``{"yaw": ...}``.
        cache: Frames kept in memory.
    """
    seqs = discover_sequences(list_files(folder))
    if not seqs:
        raise FileNotFoundError(f"no sequence found under {folder}")
    if isinstance(which, str):
        match = [s for s in seqs if s["name"] == which or s["root"] == which]
        if not match:
            raise KeyError(f"{which} not in {[s['name'] for s in seqs]}")
        info = match[0]
    else:
        info = seqs[which]
    return SyntheticSequence(folder, info, axes=axes, cache=cache)


def find_node(node: str | None = None) -> str | None:
    """Path of the ``node`` executable (argument, ``$NODE``, then ``PATH``)."""
    for cand in (node, os.environ.get("NODE"), "node"):
        if cand and (os.path.isfile(cand) or shutil.which(cand)):
            return cand if os.path.isfile(cand) else shutil.which(cand)
    return None


def generate(folder: str, seed: int = 1, scenario: str = "urban", frames: int = 60, rate: int = 1,
             images: bool = False, name: str | None = None, node: str | None = None,
             extra: list | None = None, quiet: bool = True, timeout: float | None = None) -> str:
    """Generate a sequence with the JavaScript generator.

    Args:
        folder: Output parent folder; the sequence goes to ``folder/name``.
        seed: Random seed (same seed and options give byte-identical files).
        scenario: One of :data:`SCENARIOS`.
        frames: Number of key frames.
        rate: Export rate in Hz (1 or 10; the simulation runs at 10 Hz).
        images: Also render the 7 camera images (needs Chrome; much slower).
        name: Sequence folder name (default ``sequence_<seed:02d>``).
        node: ``node`` executable.
        extra: Extra CLI flags for ``scripts/synth-export.mjs`` (e.g. ``["--beams", "32"]``).
        quiet: Hide the progress output.
        timeout: Seconds before giving up.

    Returns:
        Path of the generated sequence folder.
    """
    exe = find_node(node)
    if exe is None:
        raise FileNotFoundError("node not found; install Node.js 18+ or pass node=...")
    if scenario not in SCENARIOS:
        raise ValueError(f"unknown scenario {scenario!r}; known: {', '.join(SCENARIOS)}")
    name = name or f"sequence_{int(seed):02d}"
    cmd = [exe, _SCRIPT, "--out", os.path.abspath(folder), "--name", name, "--seed", str(int(seed)),
           "--scenario", scenario, "--frames", str(int(frames)), "--rate", str(int(rate))]
    if not images:
        cmd.append("--no-images")
    if quiet:
        cmd.append("--quiet")
    cmd += [str(x) for x in (extra or [])]
    res = subprocess.run(cmd, cwd=_REPO, capture_output=quiet, text=True, timeout=timeout)
    if res.returncode != 0:
        msg = (res.stderr or res.stdout or "").strip() if quiet else ""
        raise RuntimeError(f"synth export failed ({res.returncode}): {msg}")
    return os.path.join(os.path.abspath(folder), name)
