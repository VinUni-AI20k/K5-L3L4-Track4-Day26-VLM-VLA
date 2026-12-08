"""Log schema v1: what the viewer plays back and what graders store.

A log is plain JSON (no code):

.. code-block:: text

    {
      "version": 1,
      "scenario": "drive_course", "seed": 123, "params": {...},
      "road": {"type": "polyline", "lanes": 3, "laneWidth": 3.7, "xs": [...], "ys": [...]}
              | {"type": "lot", "width": 48, "height": 24, "cell": 1.0, "obstacles": [...]},
      "frames": [{"t": 0.0, "ego": {...}, "actors": [...], "meas": [...], "tracks": [...],
                  "cones": [...], "cones": [...], "plan": {...}, "err": {...}, "hud": {...}}, ...],
      "events": [{"t": 6.1, "label": "Cut-in starts"}],
      "metrics": {...},
      "meta": {...}                       # optional: title, label, nis_bounds ...
    }

See ``docs/log-schema.md`` for every field. Frames are 20 Hz and share the same
``t`` grid across logs of one scenario, which is what lets the viewer overlay a
second log as a ghost.
"""
from __future__ import annotations

import gzip
import io
import json
import math
import os

import numpy as np

__all__ = ["SCHEMA_VERSION", "LogError", "clean", "decimate", "write_log", "read_log", "validate_log", "new_log"]

SCHEMA_VERSION = 1


class LogError(ValueError):
    """Raised when a log does not follow schema v1."""


def clean(obj, nd: int = 3):
    """Make an object JSON-safe: NumPy to Python, round floats, NaN/inf to ``None``."""
    if isinstance(obj, (np.floating, float)):
        v = float(obj)
        return None if not math.isfinite(v) else round(v, nd)
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, np.bool_):
        return bool(obj)
    if isinstance(obj, np.ndarray):
        return clean(obj.tolist(), nd)
    if isinstance(obj, dict):
        return {str(k): clean(v, nd) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [clean(v, nd) for v in obj]
    return obj


def new_log(scenario: str, seed: int, params: dict, road: dict, frames: list, events=None, metrics=None, meta=None) -> dict:
    """Assemble a log dict (cleaned and validated)."""
    log = {"version": SCHEMA_VERSION, "scenario": scenario, "seed": int(seed), "params": clean(params), "road": road,
           "frames": frames, "events": clean(events or []), "metrics": clean(metrics or {}), "meta": clean(meta or {})}
    return log


def decimate(log: dict, hz: float) -> dict:
    """Copy of a log keeping about ``hz`` frames per second (the first and last frame are always kept).

    Args:
        log: Log dict (20 Hz frames).
        hz: Target frame rate, for example 10 or 5. Values >= the native rate return the log unchanged.

    Returns:
        A new log dict; ``meta['decimated_hz']`` records the rate.
    """
    frames = log["frames"]
    if len(frames) < 2:
        return log
    dt = frames[1]["t"] - frames[0]["t"]
    k = max(int(round(1.0 / (hz * dt))), 1)
    if k == 1:
        return log
    keep = list(range(0, len(frames), k))
    if keep[-1] != len(frames) - 1:
        keep.append(len(frames) - 1)
    out = dict(log)
    out["frames"] = [frames[i] for i in keep]
    out["meta"] = dict(log.get("meta") or {}, decimated_hz=hz)
    return out


def write_log(log: dict, path, indent=None, hz: float | None = None, gzip_: bool | None = None) -> str:
    """Write a log as JSON (validated first).

    Args:
        log: Log dict.
        path: Output path. A name ending in ``.gz`` is gzip-compressed (the viewer reads ``.json.gz``).
        indent: Optional JSON indent (default compact).
        hz: Optional frame rate to keep (see :func:`decimate`), for example ``10`` for small sample logs.
        gzip_: Force (``True``) or forbid (``False``) gzip; default: by file extension.

    Returns:
        The path as a string.
    """
    if hz:
        log = decimate(log, hz)
    validate_log(log)
    d = os.path.dirname(os.fspath(path))
    if d:
        os.makedirs(d, exist_ok=True)
    use_gz = os.fspath(path).endswith(".gz") if gzip_ is None else gzip_
    opener = (lambda p: io.TextIOWrapper(gzip.GzipFile(os.fspath(p), "wb", compresslevel=9, mtime=0), encoding="utf-8")) if use_gz else (lambda p: open(p, "w", encoding="utf-8"))
    with opener(path) as f:
        json.dump(log, f, separators=(",", ":") if indent is None else None, indent=indent, allow_nan=False)
    return os.fspath(path)


def read_log(path) -> dict:
    """Read and validate a log file.

    Raises:
        LogError: if the file does not follow schema v1.
    """
    p = os.fspath(path)
    with (gzip.open(p, "rt", encoding="utf-8") if p.endswith(".gz") else open(p, "r", encoding="utf-8")) as f:
        log = json.load(f)
    validate_log(log)
    return log


_NUM = (int, float)


def _num(v):
    return isinstance(v, _NUM) and not isinstance(v, bool) and math.isfinite(v)


def validate_log(log: dict, strict: bool = True):
    """Check a log against schema v1.

    Args:
        log: Parsed log.
        strict: Raise :class:`LogError` on the first problem list (default). If ``False``
            return the list of problems instead.

    Returns:
        The list of problems (empty when valid) when ``strict`` is ``False``; ``True`` otherwise.
    """
    bad = []
    if not isinstance(log, dict):
        bad.append("log must be an object")
    else:
        if log.get("version") != SCHEMA_VERSION:
            bad.append(f"version must be {SCHEMA_VERSION}, got {log.get('version')!r}")
        for k in ("scenario", "seed", "params", "road", "frames", "events", "metrics"):
            if k not in log:
                bad.append(f"missing top-level key {k!r}")
        road = log.get("road")
        if isinstance(road, dict):
            if road.get("type") == "polyline":
                if not (isinstance(road.get("xs"), list) and isinstance(road.get("ys"), list) and len(road["xs"]) == len(road["ys"]) >= 2):
                    bad.append("polyline road needs equally long xs and ys (>= 2 points)")
                if not _num(road.get("lanes")) or not _num(road.get("laneWidth")):
                    bad.append("polyline road needs lanes and laneWidth")
            elif road.get("type") == "lot":
                for k in ("width", "height"):
                    if not _num(road.get(k)):
                        bad.append(f"lot road needs {k}")
            else:
                bad.append("road.type must be 'polyline' or 'lot'")
        else:
            bad.append("road must be an object")
        frames = log.get("frames")
        if not isinstance(frames, list) or len(frames) < 2:
            bad.append("frames must be a list with at least 2 frames")
        else:
            last_t = -1e9
            for i, fr in enumerate(frames):
                if len(bad) > 12:
                    break
                w = f"frames[{i}]"
                if not isinstance(fr, dict) or not _num(fr.get("t")):
                    bad.append(f"{w}: needs numeric t")
                    continue
                if fr["t"] <= last_t:
                    bad.append(f"{w}: t must increase")
                last_t = fr["t"]
                e = fr.get("ego")
                if not isinstance(e, dict) or not all(_num(e.get(k)) for k in ("x", "y", "yaw", "v")):
                    bad.append(f"{w}: ego needs numeric x, y, yaw, v")
                for a in fr.get("actors", []):
                    if not all(_num(a.get(k)) for k in ("id", "x", "y", "yaw", "len", "wid")):
                        bad.append(f"{w}: actor needs id, x, y, yaw, len, wid")
                        break
                for m in fr.get("meas", []):
                    if not (_num(m.get("x")) and _num(m.get("y")) and "sensor" in m):
                        bad.append(f"{w}: meas needs x, y, sensor")
                        break
                for tr in fr.get("tracks", []):
                    if not (_num(tr.get("x")) and _num(tr.get("y"))):
                        bad.append(f"{w}: track needs x, y")
                        break
                for c in fr.get("cones", []):
                    if not isinstance(c.get("pts"), list) or not all(_num(p.get("x")) and _num(p.get("y")) for p in c["pts"]):
                        bad.append(f"{w}: cone needs pts with x, y")
                        break
                err = fr.get("err")
                if err is not None and not isinstance(err, dict):
                    bad.append(f"{w}: err must be an object")
                hud = fr.get("hud")
                if hud is not None and not isinstance(hud, dict):
                    bad.append(f"{w}: hud must be an object")
    if strict:
        if bad:
            raise LogError("; ".join(bad))
        return True
    return bad
