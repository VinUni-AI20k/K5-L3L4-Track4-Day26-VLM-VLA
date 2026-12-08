"""Run a learner's ``detect`` / ``track`` / ``predict`` on real (or synthetic) frames and score them.

This is the job the live loop runs in a child process (see :mod:`avsim.realdata.live_run`).
The learner's file may define any of::

    def detect(points):            # points: (n, 4) float32 array x, y, z, intensity (vehicle frame)
        return boxes               # list of dicts {x, y, z, len, wid, hgt, yaw, cls?, score?} or an (k, 7+) array
    def track(dets, t):            # dets: list of box dicts of this frame, t: seconds since the first frame
        return tracks              # list of dicts {id, x, y, ...} or an (k, 3+) array [id, x, y, ...]
    def predict(tracks):           # tracks: the list track() returned for this frame (or the reference tracks)
        return paths               # {id: [[t, x, y], ...]} or [{id, points: [[t, x, y], ...]}]; t in seconds ahead
    def reset():                   # optional: called once before the first frame

Missing stages use the reference: detections from the classical pipeline (or the labels),
the reference Kalman tracker, constant-velocity prediction. Everything is in the vehicle frame of
each frame (no ego pose), so tracking and prediction are scored on motion relative to the ego vehicle,
the same convention as :func:`avsim.realdata.evaluate_predictions` without poses.

Scores (against the labels):

* detection: precision, recall, mean BEV IoU (Hungarian on centre distance <= 2 m, labels with at least
  5 LiDAR points of the clean cloud, within 50 m);
* tracking: ID switches, fragmentations, MOTA. Labels carry no track ids, so the ground-truth ids come
  from the reference tracker run on all labels (clean boxes, reliable association);
* prediction: ADE and FDE over the next ``horizon`` seconds against the future label positions of the
  matched ground-truth track (linear interpolation of the predicted path at the label times).

:func:`run_job` returns a schema-v1 log (so the live server accepts it) carrying the overlay in
``log["realdata_live"]`` (format in ``docs/live.md``).
"""
from __future__ import annotations

import importlib.util
import math
import os
import sys
import time

import numpy as np

from .. import faults as _faults
from .detections import load_detections_2d, load_detections_3d
from .discover import load_sequence
from .fusion import cameras_from_calib, fuse_frame
from .hungarian import hungarian
from .perception import evaluate_detections, run_pipeline, visible_labels
from .tracking import Tracker, motion_state, predict_path

__all__ = ["load_user_module", "user_stages", "run_job", "normalize_boxes", "normalize_tracks", "normalize_paths",
           "tracking_scores", "prediction_scores", "SCHEMA"]

SCHEMA = 1
_MODULE = "avsim_live_user"
MATCH_DIST = 2.0
MAX_RANGE = 50.0
HORIZON = 3.0


def load_user_module(path: str):
    """Import the learner's file under a private module name (fresh every call)."""
    path = os.path.abspath(path)
    if not os.path.isfile(path):
        raise FileNotFoundError(f"user file not found: {path}")
    d = os.path.dirname(path)
    if d not in sys.path:
        sys.path.insert(0, d)
    sys.modules.pop(_MODULE, None)
    spec = importlib.util.spec_from_file_location(_MODULE, path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[_MODULE] = mod
    spec.loader.exec_module(mod)
    return mod


def user_stages(mod) -> dict:
    """Which of detect / track / predict / reset the module defines (callables only)."""
    return {k: callable(getattr(mod, k, None)) for k in ("detect", "track", "predict", "reset")}


# ----------------------------------------------------------------------------------------------- normalisation
def _f(v, default=0.0):
    try:
        v = float(v)
    except (TypeError, ValueError):
        return default
    return v if math.isfinite(v) else default


def normalize_boxes(out, where="detect") -> list:
    """Learner boxes -> list of ``{x, y, z, len, wid, hgt, yaw, cls, score}`` (array columns x y z len wid hgt yaw [cls] [score])."""
    if out is None:
        return []
    if isinstance(out, np.ndarray):
        a = np.atleast_2d(np.asarray(out, np.float64))
        if a.size == 0:
            return []
        if a.shape[1] < 7:
            raise ValueError(f"{where}() returned an array with {a.shape[1]} columns; expected x y z len wid hgt yaw [cls] [score]")
        rows = [dict(x=r[0], y=r[1], z=r[2], len=r[3], wid=r[4], hgt=r[5], yaw=r[6], cls=r[7] if len(r) > 7 else 1, score=r[8] if len(r) > 8 else None) for r in a]
    else:
        rows = list(out)
    boxes = []
    for b in rows:
        if not isinstance(b, dict):
            raise ValueError(f"{where}() must return a list of dicts or an array, got an item of type {type(b).__name__}")
        bx = {"x": _f(b.get("x")), "y": _f(b.get("y")), "z": _f(b.get("z")), "len": max(0.1, _f(b.get("len", b.get("l")), 1.0)),
              "wid": max(0.1, _f(b.get("wid", b.get("w")), 1.0)), "hgt": max(0.1, _f(b.get("hgt", b.get("h")), 1.5)), "yaw": _f(b.get("yaw")),
              "cls": int(_f(b.get("cls", b.get("class")), 1)) or 1}
        sc = b.get("score")
        if sc is not None:
            bx["score"] = _f(sc)
        boxes.append(bx)
    return boxes


def normalize_tracks(out, dets=None) -> list:
    """Learner tracks -> list of ``{id, x, y, z, len, wid, hgt, yaw, cls, vx, vy}`` (array columns id x y [vx vy])."""
    if out is None:
        return []
    if isinstance(out, np.ndarray):
        a = np.atleast_2d(np.asarray(out, np.float64))
        if a.size == 0:
            return []
        if a.shape[1] < 3:
            raise ValueError("track() returned an array with fewer than 3 columns; expected id x y [vx vy]")
        rows = [dict(id=r[0], x=r[1], y=r[2], vx=r[3] if len(r) > 3 else 0.0, vy=r[4] if len(r) > 4 else 0.0) for r in a]
    else:
        rows = list(out)
    tracks = []
    for t in rows:
        if not isinstance(t, dict) or "id" not in t:
            raise ValueError("track() must return dicts with at least 'id', 'x', 'y' (or an array [id, x, y, ...])")
        tid = t["id"]
        tid = int(tid) if isinstance(tid, (int, float, np.integer, np.floating)) and float(tid).is_integer() else str(tid)
        tracks.append({"id": tid, "x": _f(t.get("x")), "y": _f(t.get("y")), "z": _f(t.get("z")), "len": max(0.1, _f(t.get("len"), 4.0)),
                       "wid": max(0.1, _f(t.get("wid"), 1.8)), "hgt": max(0.1, _f(t.get("hgt"), 1.5)), "yaw": _f(t.get("yaw")),
                       "cls": int(_f(t.get("cls"), 1)) or 1, "vx": _f(t.get("vx")), "vy": _f(t.get("vy"))})
    return tracks


def normalize_paths(out, step: float = 0.5) -> list:
    """Learner paths -> list of ``{id, points: [[t, x, y], ...]}`` sorted by t (rows of 2 values get t = step, 2 step, ...)."""
    if out is None:
        return []
    items = out.items() if isinstance(out, dict) else [((p.get("id") if isinstance(p, dict) else None), p) for p in out]
    paths = []
    for tid, p in items:
        if isinstance(p, dict):
            tid = p.get("id", tid)
            p = p.get("points", p.get("path"))
        a = np.atleast_2d(np.asarray(p, np.float64)) if p is not None else np.zeros((0, 3))
        if a.size == 0:
            continue
        if a.shape[1] == 2:
            a = np.column_stack([step * np.arange(1, len(a) + 1), a])
        if a.shape[1] < 3:
            raise ValueError("predict() paths must be rows of [t, x, y] (or [x, y] every 0.5 s)")
        a = a[np.argsort(a[:, 0], kind="stable"), :3]
        a = a[np.all(np.isfinite(a), axis=1)]
        if len(a):
            tid = int(tid) if isinstance(tid, (int, float, np.integer, np.floating)) and float(tid).is_integer() else tid
            paths.append({"id": tid, "points": [[round(float(t), 3), round(float(x), 3), round(float(y), 3)] for t, x, y in a]})
    return paths


# ----------------------------------------------------------------------------------------------- scoring
def _match(objs, gts, max_dist=MATCH_DIST):
    """Hungarian on BEV centre distance; returns {obj index: gt index}."""
    if not objs or not gts:
        return {}
    cost = [[(d if d <= max_dist else math.inf) for d in (math.hypot(o["x"] - g["x"], o["y"] - g["y"]) for g in gts)] for o in objs]
    return {r: c for r, c in hungarian(cost)["pairs"]}


def tracking_scores(frames) -> dict:
    """CLEAR-style scores. ``frames``: list of ``{"tracks": [...], "gt": [{gid, x, y}]}``.

    Returns ``{id_switches, fragmentations, mota, track_recall, matches}`` where ``matches[k]`` maps track index -> gt index.
    """
    last_user, was_matched, gt_total = {}, {}, 0
    idsw = frag = fp = fn = tp = 0
    matches = []
    for f in frames:
        gts, trs = f["gt"], f["tracks"]
        m = _match(trs, gts)
        matches.append(m)
        gt_total += len(gts)
        tp += len(m)
        fp += len(trs) - len(m)
        fn += len(gts) - len(m)
        matched_g = {}
        for ti, gi in m.items():
            matched_g[gts[gi]["gid"]] = trs[ti]["id"]
        for g in gts:
            gid = g["gid"]
            if gid in matched_g:
                uid = matched_g[gid]
                if gid in last_user and last_user[gid] != uid:
                    idsw += 1
                if gid in was_matched and not was_matched[gid] and gid in last_user:
                    frag += 1
                last_user[gid] = uid
                was_matched[gid] = True
            elif gid in was_matched:
                was_matched[gid] = False
    mota = 1.0 - (fn + fp + idsw) / gt_total if gt_total else 0.0
    return {"id_switches": idsw, "fragmentations": frag, "mota": mota, "track_recall": tp / gt_total if gt_total else 0.0, "matches": matches}


def prediction_scores(frames, horizon=HORIZON, fde_tol=0.5) -> dict:
    """ADE/FDE of learner paths. ``frames``: ``{"t", "tracks", "paths", "gt": [{gid, x, y}], "match": {track idx: gt idx}}``."""
    future = {}  # gid -> list of (k, t, x, y)
    for k, f in enumerate(frames):
        for g in f["gt"]:
            future.setdefault(g["gid"], []).append((k, f["t"], g["x"], g["y"]))
    ades, fdes = [], []
    for k, f in enumerate(frames):
        by_id = {p["id"]: p for p in f["paths"]}
        for ti, gi in f["match"].items():
            p = by_id.get(f["tracks"][ti]["id"])
            if p is None:
                continue
            gid = f["gt"][gi]["gid"]
            fut = [(t - f["t"], x, y) for (j, t, x, y) in future.get(gid, []) if j > k and 0 < t - f["t"] <= horizon + 1e-6]
            if not fut or fut[-1][0] < horizon - fde_tol:
                continue
            P = np.asarray(p["points"], np.float64)
            if P[0, 0] > 0:
                P = np.vstack([[0.0, f["tracks"][ti]["x"], f["tracks"][ti]["y"]], P])
            errs = []
            for dt, x, y in fut:
                px, py = np.interp(dt, P[:, 0], P[:, 1]), np.interp(dt, P[:, 0], P[:, 2])
                errs.append(math.hypot(px - x, py - y))
            ades.append(sum(errs) / len(errs))
            fdes.append(errs[-1])
    return {"ade": float(np.mean(ades)) if ades else None, "fde": float(np.mean(fdes)) if fdes else None, "n_paths": len(ades)}


# ----------------------------------------------------------------------------------------------- job
def _frame_range(n, scope, frame, dt):
    frame = max(0, min(n - 1, int(frame)))
    if scope == "frame":
        return [frame]
    if scope == "window":
        return list(range(frame, n))
    return list(range(n))


def _box_out(b, **extra):
    o = {k: round(float(b[k]), 3) for k in ("x", "y", "z", "len", "wid", "hgt", "yaw")}
    o["cls"] = int(b.get("cls", 1))
    if b.get("score") is not None:
        o["score"] = round(float(b["score"]), 3)
    o.update(extra)
    return o


def run_job(folder, user_file, which=0, scope="frame", frame=0, faults="clear", detector="yours", seed=1, window_s=5.0,
            detections=None, detections2d=None, **_ignored):
    """One live run: load frames, apply faults, run the learner's stages, score, return a log with the overlay.

    Args:
        folder: Sequence folder (or a parent of several).
        user_file: The learner's ``.py`` file.
        which: Sequence index or name.
        scope: ``"frame"`` (the selected frame), ``"window"`` (the selected frame and the next ``window_s`` seconds)
            or ``"sequence"``.
        frame: Selected frame index.
        faults: Fault preset name (see :mod:`avsim.faults`) or a configuration dict.
        detector: ``"yours"`` (the file's ``detect``), ``"pipeline"`` (reference classical pipeline), ``"labels"``,
            ``"pointpillars"`` (3D boxes of ``detections``) or ``"fusion"`` (those boxes fused with ``detections2d``, per frame;
            the sequence-level heading fix is left to the viewer).
        seed: Fault seed.
        detections: 3D detections file or text (see ``docs/detections.md``) for ``detector="pointpillars"``/``"fusion"``.
        detections2d: 2D (YOLO-style) detections file or text, used by ``detector="fusion"``.
    """
    t_start = time.perf_counter()
    seq = load_sequence(folder, which=which)
    n = len(seq)
    if n == 0:
        raise ValueError("the sequence has no frames")
    mod = load_user_module(user_file)
    st = user_stages(mod)
    if not (st["detect"] or st["track"] or st["predict"]):
        raise ValueError(f"{os.path.basename(user_file)} defines none of detect(points), track(dets, t), predict(tracks)")
    if detector == "yours" and not st["detect"]:
        detector = "pipeline"
    ext3 = ext2 = cams = None
    if detector in ("pointpillars", "fusion"):
        if detections is None:
            raise ValueError(f'detector="{detector}" needs detections=<file with 3D boxes>')
        stamps = [int(f["ms"]) for f in seq.info["frames"]]
        ext3 = load_detections_3d(detections, stamps=stamps, sequence=seq.info.get("name"))["by_stamp"]
        if detector == "fusion":
            if detections2d is None or seq.calib is None:
                raise ValueError('detector="fusion" needs detections2d=<2D boxes file> and a calibration in the sequence')
            ext2 = load_detections_2d(detections2d)["by_stamp"]
            cams = cameras_from_calib(seq.calib, seq.axes)
    times = seq.times
    idx = _frame_range(n, scope, frame, None)
    if scope == "window":
        idx = [k for k in idx if times[k] - times[idx[0]] <= window_s + 1e-6]
    cfg = _faults.normalize_faults(faults)
    if st["reset"]:
        mod.reset()
    gt_tracker = Tracker(anisotropic=False)
    ref_tracker = None if st["track"] else Tracker(anisotropic=False)
    out_frames, eval_frames, det_tot = [], [], {"tp": 0, "fp": 0, "fn": 0, "iou": 0.0}
    det_ms = []
    for k in idx:
        fr = seq.frame(k)
        clean = fr["xyz"]
        f2 = _faults.apply_lidar_faults(fr, cfg, seed) if _faults.lidar_active(cfg) else fr
        pts = np.column_stack([f2["xyz"], f2["intensity"]]).astype(np.float32)
        labels = [b for b in fr["labels"] if math.hypot(b["x"], b["y"]) <= MAX_RANGE]
        gids, _ = gt_tracker.step(float(fr["t"]), labels)
        _, counts = visible_labels(clean, labels, 5)
        vis_mask = [c >= 5 for c in counts]
        gts = [dict(b, gid=g) for b, g, v in zip(labels, gids, vis_mask) if v]
        t0 = time.perf_counter()
        if detector == "yours":
            dets = normalize_boxes(mod.detect(pts), "detect")
        elif detector == "labels":
            dets = [dict(b) for b in gts]
        elif detector == "pointpillars":
            dets = normalize_boxes(ext3.get(str(int(fr["ms"])), []), "detections")
        elif detector == "fusion":
            fz = fuse_frame(boxes3d=ext3.get(str(int(fr["ms"])), []), dets2d=ext2.get(str(int(fr["ms"])), {}), xyz=f2["xyz"], cameras=cams)
            dets = normalize_boxes(fz["boxes"], "fusion")
        else:
            dets = normalize_boxes(run_pipeline(f2["xyz"])["detections"], "pipeline")
        det_ms.append((time.perf_counter() - t0) * 1000)
        ev = evaluate_detections(dets, gts, max_dist=MATCH_DIST, max_range=MAX_RANGE)
        det_tot["tp"] += len(ev["tp"])
        det_tot["fp"] += len(ev["fp"])
        det_tot["fn"] += len(ev["fn"])
        det_tot["iou"] += sum(m["iou"] for m in ev["tp"])
        tp_det = {m["det"] for m in ev["tp"]}
        tp_gt = {m["gt"] for m in ev["tp"]}
        t_rel = float(fr["t"])
        if st["track"]:
            tracks = normalize_tracks(mod.track([dict(d) for d in dets], t_rel), dets)
        else:
            ids, states = ref_tracker.step(t_rel, dets)
            by = {s["id"]: s for s in states}
            tracks = []
            for d, tid in zip(dets, ids):
                s = by.get(tid)
                if s is not None and s["confirmed"]:
                    tracks.append({"id": tid, "x": d["x"], "y": d["y"], "z": d["z"], "len": d["len"], "wid": d["wid"], "hgt": d["hgt"], "yaw": d["yaw"],
                                   "cls": d["cls"], "vx": s["vx"], "vy": s["vy"], "_state": s})
        if st["predict"]:
            paths = normalize_paths(mod.predict([{k2: v for k2, v in t.items() if k2 != "_state"} for t in tracks]))
        else:
            paths = []
            for t in tracks:
                s = t.get("_state") or {"x": t["x"], "y": t["y"], "vx": t["vx"], "vy": t["vy"], "yaw": t["yaw"], "omega": 0.0}
                pp = predict_path("cv", motion_state(dict(s, x=t["x"], y=t["y"])), horizon=HORIZON, step=0.5)
                paths.append({"id": t["id"], "points": [[round(p["t"], 3), round(p["x"], 3), round(p["y"], 3)] for p in pp[1:]]})
        for t in tracks:
            t.pop("_state", None)
        eval_frames.append({"t": t_rel, "tracks": tracks, "paths": paths, "gt": [{"gid": g["gid"], "x": g["x"], "y": g["y"]} for g in gts]})
        out_frames.append({
            "index": int(k), "ms": int(fr["ms"]), "t": round(t_rel, 3), "n_points": int(len(pts)), "detect_ms": round(det_ms[-1], 1),
            "boxes3d": [_box_out(d, status="tp" if i in tp_det else "fp") for i, d in enumerate(dets)],
            "gt": [_box_out(g, id=int(g["gid"]), status="tp" if j in tp_gt else "fn") for j, g in enumerate(gts)],
            "tracks": [{"id": t["id"], "x": round(t["x"], 3), "y": round(t["y"], 3), "cls": t["cls"], "vx": round(t["vx"], 3), "vy": round(t["vy"], 3)} for t in tracks],
            "paths": paths,
        })
    ts = tracking_scores(eval_frames)
    for f, m in zip(eval_frames, ts["matches"]):
        f["match"] = m
    ps = prediction_scores(eval_frames)
    for f, m in zip(out_frames, ts["matches"]):
        ids = {f["tracks"][ti]["id"]: f["gt"][gi]["id"] for ti, gi in m.items()} if f["tracks"] else {}
        for t in f["tracks"]:
            t["gt_id"] = ids.get(t["id"])
    tp, fp, fn = det_tot["tp"], det_tot["fp"], det_tot["fn"]
    metrics = {
        "precision": tp / (tp + fp) if tp + fp else 0.0, "recall": tp / (tp + fn) if tp + fn else 0.0,
        "mean_iou": det_tot["iou"] / tp if tp else 0.0, "det_fp": fp, "det_fn": fn,
        "detect_ms": float(np.mean(det_ms)) if det_ms else 0.0, "frames_run": len(idx),
    }
    if len(idx) >= 2:
        metrics.update(id_switches=ts["id_switches"], fragmentations=ts["fragmentations"], mota=ts["mota"])
    if ps["ade"] is not None:
        metrics.update(ade=ps["ade"], fde=ps["fde"], n_paths=ps["n_paths"])
    stages = {"detect": detector if detector != "yours" else "yours", "track": "yours" if st["track"] else "reference",
              "predict": "yours" if st["predict"] else "cv"}
    overlay = {"schema": SCHEMA, "kind": "realdata-live", "sequence": seq.info.get("name"), "scope": scope, "frame": int(idx[0]),
               "faults": cfg, "faults_text": _faults.describe_faults(cfg), "stages": stages, "frames": out_frames,
               "horizon": HORIZON, "labels_found": any(f["gt"] for f in out_frames) or any(seq.info["frames"][k].get("labels") for k in idx), "wall_ms": round((time.perf_counter() - t_start) * 1000, 1)}
    return _wrap_log(overlay, metrics, {"scope": scope, "frame": int(frame), "faults": faults if isinstance(faults, str) else "custom", "detector": detector})


def _wrap_log(overlay, metrics, params) -> dict:
    """A minimal schema-v1 log (ego at the origin, detections as actors) that carries the overlay."""
    frames = []
    for f in overlay["frames"]:
        frames.append({"t": f["t"], "ego": {"x": 0.0, "y": 0.0, "yaw": 0.0, "v": 0.0},
                       "actors": [{"id": i + 1, "x": b["x"], "y": b["y"], "yaw": b["yaw"], "len": b["len"], "wid": b["wid"]} for i, b in enumerate(f["boxes3d"])]})
    if len(frames) == 1:
        frames.append(dict(frames[0], t=frames[0]["t"] + 0.1))
    from .. import log as _log
    return {"version": _log.SCHEMA_VERSION, "scenario": "realdata_live", "seed": 0, "params": params,
            "road": {"type": "polyline", "xs": [-20.0, 60.0], "ys": [0.0, 0.0], "lanes": 1, "laneWidth": 3.5},
            "frames": frames, "events": [], "metrics": metrics, "realdata_live": overlay}
