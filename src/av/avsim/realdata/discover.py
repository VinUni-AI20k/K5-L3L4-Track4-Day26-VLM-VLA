"""Find ONCE-style sequences in a folder and load frames (mirrors ``src/data/discover.js``).

A sequence folder has ``calib.json``, ``lidar/<ms>.bin``, ``cameras/<cam>/<ms>.jpg`` and
``labels/<ms>.txt``; labels may instead sit in a sibling tree such as
``Labels-X/sequence_01/<ms>.txt`` next to ``Data-X/sequence_01``. The folder given can
be one sequence or any parent of several.
"""
from __future__ import annotations

import os
import re
from functools import lru_cache

import numpy as np

from .once import parse_bin, parse_calib, parse_labels, points_to_vehicle, box_to_vehicle, resolve_axes, stamp_of, drop_ego_labels

__all__ = ["discover_sequences", "list_files", "load_sequence", "Sequence"]


def _dir(p):
    return p.rsplit("/", 1)[0] if "/" in p else ""


def _base(p):
    return p.rsplit("/", 1)[-1]


def _join(a, b):
    return f"{a}/{b}" if a else b


def list_files(folder: str):
    """Relative paths (``/`` separators) of all files under ``folder`` (hidden files and zips skipped)."""
    out = []
    for root, dirs, files in os.walk(folder):
        dirs[:] = sorted(d for d in dirs if not d.startswith("."))
        rel = os.path.relpath(root, folder).replace(os.sep, "/")
        rel = "" if rel == "." else rel
        for f in sorted(files):
            if f.startswith(".") or f.lower().endswith(".zip"):
                continue
            out.append(_join(rel, f))
    return out


def _norm(p):
    p = str(p).replace("\\", "/")
    p = re.sub(r"^\.?/+", "", p)
    return re.sub(r"/{2,}", "/", p)


def _stamp_map(paths):
    m = {}
    for p in paths:
        s = stamp_of(p)
        if s is not None:
            m[s] = p
    return m


def _nearest(m, keys, ms, tol):
    if ms in m:
        return m[ms]
    if not keys:
        return None
    i = int(np.searchsorted(keys, ms))
    best = None
    for j in (i - 1, i):
        if 0 <= j < len(keys) and (best is None or abs(keys[j] - ms) < abs(best - ms)):
            best = keys[j]
    return m[best] if best is not None and abs(best - ms) <= tol else None


def _suffix_score(a, b):
    sa = re.sub(r"^(data|lidar|raw|seq(uence)?s?)", "", a, flags=re.I)
    sb = re.sub(r"^labels?", "", b, flags=re.I)
    return 2 if sa.lower() == sb.lower() else 0


def discover_sequences(paths, camera_tol_ms: int = 50):
    """Find sequences in a list of relative paths (same rules and output as the JavaScript version).

    Returns:
        List of dicts ``{name, root, calib, labels_root, cameras, frames, missing, gaps}``; each frame is
        ``{index, ms, t, lidar, labels, cameras}``.
    """
    allp = [_norm(p) for p in paths]
    by_dir = {}
    for p in allp:
        by_dir.setdefault(_dir(p), []).append(p)
    roots = set()
    for p in allp:
        if _base(p) == "calib.json":
            roots.add(_dir(p))
        if p.lower().endswith(".bin") and _base(_dir(p)).lower() == "lidar":
            roots.add(_dir(_dir(p)))
    label_dirs = []
    for d, files in by_dir.items():
        if not any(f.lower().endswith(".txt") and stamp_of(f) is not None for f in files):
            continue
        parts = d.split("/")
        li = next((i for i, c in enumerate(parts) if re.match(r"^label", c, re.I)), -1)
        if li < 0 or any(d == _join(r, "labels") for r in roots):
            continue
        label_dirs.append({"dir": d, "name": _base(d), "top": parts[li], "parent": "/".join(parts[:li])})
    out = []
    for root in sorted(roots):
        name = _base(root) or "sequence"
        calib = next((f for f in by_dir.get(root, []) if _base(f) == "calib.json"), None)
        lidar = _stamp_map([f for f in by_dir.get(_join(root, "lidar"), []) if f.lower().endswith(".bin")])
        labels_root = _join(root, "labels")
        lab_files = [f for f in by_dir.get(labels_root, []) if f.lower().endswith(".txt")]
        if not lab_files:
            labels_root = None
            parts = root.split("/")
            data_top = parts[-2] if len(parts) > 1 else ""
            parent = "/".join(parts[:-2])
            best, bs = None, -1
            for L in label_dirs:
                if L["name"] != name:
                    continue
                s = (4 if L["parent"] == parent else 0) + _suffix_score(data_top, L["top"])
                if s > bs:
                    best, bs = L, s
            if best:
                labels_root = best["dir"]
                lab_files = [f for f in by_dir[best["dir"]] if f.lower().endswith(".txt")]
        labels = _stamp_map(lab_files)
        cam_root = _join(root, "cameras")
        cams, cam_maps = [], {}
        for d, files in by_dir.items():
            if _dir(d) != cam_root:
                continue
            m = _stamp_map([f for f in files if re.search(r"\.(jpe?g|png|webp)$", f, re.I)])
            if m:
                cams.append(_base(d))
                cam_maps[_base(d)] = (m, sorted(m))
        cams.sort()
        stamps = sorted(set(lidar) | (set() if lidar else set(labels)))
        missing = {"calib": calib is None, "lidar": [], "labels": [], "cameras": {c: [] for c in cams}}
        t0 = stamps[0] if stamps else 0
        frames = []
        for i, ms in enumerate(stamps):
            f = {"index": i, "ms": ms, "t": (ms - t0) / 1000.0, "lidar": lidar.get(ms), "labels": labels.get(ms), "cameras": {}}
            if not f["lidar"]:
                missing["lidar"].append(ms)
            if not f["labels"]:
                missing["labels"].append(ms)
            for c in cams:
                f["cameras"][c] = _nearest(cam_maps[c][0], cam_maps[c][1], ms, camera_tol_ms)
                if not f["cameras"][c]:
                    missing["cameras"][c].append(ms)
            frames.append(f)
        steps = sorted(frames[i + 1]["t"] - frames[i]["t"] for i in range(len(frames) - 1))
        med = steps[len(steps) >> 1] if steps else 0
        gaps = [i for i in range(1, len(frames)) if frames[i]["t"] - frames[i - 1]["t"] > 1.5 * med]
        out.append({"name": name, "root": root, "calib": calib, "labels_root": labels_root, "cameras": cams,
                    "frames": frames, "missing": missing, "gaps": gaps})
    return out


class Sequence:
    """One sequence on disk with lazy, cached frame loading (vehicle frame).

    Attributes:
        folder: Base folder the relative paths refer to.
        info: Dict from :func:`discover_sequences`.
        calib: Parsed calibration (or None).
        axes: Axes used for the sensor -> vehicle conversion.
    """

    def __init__(self, folder: str, info: dict, axes="auto", cache: int = 20):
        self.folder = folder
        self.info = info
        self.calib = parse_calib(os.path.join(folder, info["calib"])) if info["calib"] else None
        self.axes = resolve_axes(axes, self.calib)
        self._load = lru_cache(maxsize=cache)(self._load_uncached)

    def __len__(self):
        return len(self.info["frames"])

    @property
    def times(self) -> np.ndarray:
        """Frame times (s since the first frame)."""
        return np.array([f["t"] for f in self.info["frames"]])

    def _load_uncached(self, i: int):
        f = self.info["frames"][i]
        xyz = np.zeros((0, 3), np.float32)
        inten = np.zeros(0, np.float32)
        if f["lidar"]:
            raw, inten = parse_bin(os.path.join(self.folder, f["lidar"]))
            xyz = points_to_vehicle(raw, self.axes)
        labels = []
        if f["labels"]:
            with open(os.path.join(self.folder, f["labels"]), encoding="utf-8") as fh:
                labels = drop_ego_labels([box_to_vehicle(b, self.axes) for b in parse_labels(fh.read())])
        return {"index": i, "ms": f["ms"], "t": f["t"], "n": len(xyz), "xyz": xyz, "intensity": inten, "labels": labels}

    def frame(self, i: int) -> dict:
        """Frame ``i``: ``{index, ms, t, n, xyz (n,3) float32, intensity, labels}`` in the vehicle frame."""
        return self._load(int(i))

    def __iter__(self):
        for i in range(len(self)):
            yield self.frame(i)

    def image_path(self, i: int, cam: str):
        """Absolute path of a camera image (or None)."""
        p = self.info["frames"][i]["cameras"].get(cam)
        return os.path.join(self.folder, p) if p else None


def load_sequence(folder: str, which=0, axes="auto", cache: int = 20) -> Sequence:
    """Open a sequence.

    Args:
        folder: A sequence folder or a parent of several sequences.
        which: Index or name (e.g. ``"sequence_03"``) when several are found.
        axes: ``"auto"`` (from the front camera), ``"once"``, ``"kitti"`` or ``{"yaw": ...}``.
        cache: Frames kept in memory.

    Returns:
        :class:`Sequence`.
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
    return Sequence(folder, info, axes=axes, cache=cache)
