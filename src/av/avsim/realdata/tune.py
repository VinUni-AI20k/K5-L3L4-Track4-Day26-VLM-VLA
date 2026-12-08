"""Tracking and prediction under a tuning config, with scores (mirrors ``src/perception/tune.js``).

The viewer's tuning panel and its parameter sweeps run this in a Worker; the same config (copied with
"Copy config to Python") gives the same numbers here::

    from avsim.realdata import config as avcfg, tune
    cfg = avcfg.validate({"detection": {"source": "noisy"}, "tracking": {"r": 0.4}})
    res = tune.run_tuned([{"t": f["t"], "labels": f["labels"]} for f in seq], cfg)
    res["scores"]   # mota, id_switches, fragmentations, track_recall, ade, fde, n

Detection sources: ``labels`` (oracle), ``noisy`` (labels with seeded position noise, dropouts and false positives,
bit-compatible with JavaScript) or ``classical`` / any external detector (pass ``dets`` per frame).
"""
from __future__ import annotations

import copy
import math

from .config import set_path, get_path, tracker_kwargs, validate
from .hungarian import hungarian
from .jsrng import JsRng, hash_seed
from .tracking import evaluate_predictions, track_sequence

__all__ = ["noisy_detections", "detections_for", "ground_truth_ids", "tracking_scores", "run_tuned", "sweep", "MATCH_DIST"]

MATCH_DIST = 2.0


def noisy_detections(labels, k: int, d) -> list:
    """Labels -> imperfect detections for frame ``k`` (same draws, same order as JavaScript)."""
    rng = JsRng(hash_seed("det", d["seed"], k))
    out = []
    for b in labels:
        drop = rng.next() < d["dropout"]
        ex, ey, eyaw = rng.gauss(0, d["noise_pos"]), rng.gauss(0, d["noise_pos"]), rng.gauss(0, 0.05)
        if drop:
            continue
        out.append(dict(b, x=b["x"] + ex, y=b["y"] + ey, yaw=b["yaw"] + eyaw, score=0.9))
    fp = d["false_pos"]
    nf = int(math.floor(fp)) + (1 if rng.next() < fp - math.floor(fp) else 0)
    for _ in range(nf):
        x = -40 + 80 * rng.next()
        y = -20 + 40 * rng.next()
        yaw = -math.pi + 2 * math.pi * rng.next()
        out.append({"x": x, "y": y, "z": -0.9, "len": 4.2, "wid": 1.8, "hgt": 1.5, "yaw": yaw, "cls": 1, "score": 0.4})
    return out


def detections_for(frames, cfg) -> list:
    """Boxes per frame for the configured source (``frames``: ``{"t", "labels", "dets"?}``)."""
    src = cfg["detection"]["source"]
    if src == "noisy":
        return [noisy_detections(f.get("labels") or [], k, cfg["detection"]) for k, f in enumerate(frames)]
    if src == "labels":
        return [f.get("labels") or [] for f in frames]
    return [f.get("dets") or [] for f in frames]


def ground_truth_ids(frames, poses=None) -> dict:
    """Ground-truth ids per label (reference tracker on the clean labels, default parameters)."""
    r = track_sequence([{"t": f["t"], "boxes": f.get("labels") or []} for f in frames], poses=poses)
    return {"ids": [f["ids"] for f in r["frames"]], "tracked": r}


def _match(objs, gts):
    if not objs or not gts:
        return {}
    cost = [[(d if d <= MATCH_DIST else math.inf) for d in (math.hypot(o["x"] - g["x"], o["y"] - g["y"]) for g in gts)] for o in objs]
    return dict(hungarian(cost)["pairs"])


def tracking_scores(frames) -> dict:
    """CLEAR-style scores (``frames``: ``{"tracks": [{id, x, y}], "gt": [{gid, x, y}]}``), same rules as JavaScript."""
    last_user, was_matched = {}, {}
    gt_total = idsw = frag = fp = fn = tp = 0
    for f in frames:
        m = _match(f["tracks"], f["gt"])
        gt_total += len(f["gt"])
        tp += len(m)
        fp += len(f["tracks"]) - len(m)
        fn += len(f["gt"]) - len(m)
        matched_g = {f["gt"][gi]["gid"]: f["tracks"][ti]["id"] for ti, gi in m.items()}
        for g in f["gt"]:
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
    return {"id_switches": idsw, "fragmentations": frag, "mota": 1 - (fn + fp + idsw) / gt_total if gt_total else 0.0,
            "track_recall": tp / gt_total if gt_total else 0.0, "fp": fp, "fn": fn}


def run_tuned(frames, cfg=None, poses=None, gt=None) -> dict:
    """Track the configured detections and score tracking and prediction.

    Returns ``{"tracked", "eval", "scores", "gt", "dets"}``; ``scores`` has mota, id_switches, fragmentations,
    track_recall, fp, fn, ade, fde (of ``prediction.model``) and n.
    """
    cfg = validate(cfg)
    dets = detections_for(frames, cfg)
    tracked = track_sequence([{"t": f["t"], "boxes": dets[k]} for k, f in enumerate(frames)], poses=poses, **tracker_kwargs(cfg))
    ev = evaluate_predictions(tracked, horizon=cfg["prediction"]["horizon"], min_hits=cfg["tracking"]["min_hits"])
    G = gt or ground_truth_ids(frames, poses)
    sf = []
    for k, f in enumerate(frames):
        tf = tracked["frames"][k]
        by_id = {s["id"]: s for s in tf["tracks"]}
        tracks = [{"id": tid, "x": dets[k][i]["x"], "y": dets[k][i]["y"]} for i, tid in enumerate(tf["ids"]) if by_id.get(tid) and by_id[tid]["confirmed"]]
        gtl = [{"gid": G["ids"][k][i], "x": b["x"], "y": b["y"]} for i, b in enumerate(f.get("labels") or [])]
        sf.append({"tracks": tracks, "gt": gtl})
    ts = tracking_scores(sf)
    m = ev["models"][cfg["prediction"]["model"]]
    scores = dict(ts, ade=m["ade"] if m["n"] else None, fde=m["fde"] if m["n"] else None, n=m["n"])
    return {"tracked": tracked, "eval": ev, "scores": scores, "gt": G, "dets": dets}


def sweep(frames, cfg, axes, poses=None) -> dict:
    """Grid run over one or two ``{"path", "values"}`` axes; ``cells[i][j]`` are the scores."""
    cfg = validate(cfg)
    gt = ground_truth_ids(frames, poses)
    A = axes[0]
    B = axes[1] if len(axes) > 1 else {"path": None, "values": [None]}
    cells = []
    for va in A["values"]:
        row = []
        for vb in B["values"]:
            c = copy.deepcopy(cfg)
            set_path(c, A["path"], va)
            if B["path"]:
                set_path(c, B["path"], vb)
            row.append(run_tuned(frames, c, poses=poses, gt=gt)["scores"])
        cells.append(row)
    return {"axes": axes, "cells": cells, "base": [get_path(cfg, a["path"]) for a in axes]}
