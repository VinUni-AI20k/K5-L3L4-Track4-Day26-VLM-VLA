"""Late fusion of 3D LiDAR boxes and 2D image boxes (twin of ``src/perception/fusion.js``).

Steps (each can be switched off through ``steps``):

1. ``match``: project every 3D box into each camera (with distortion), take its enclosing rectangle and pair it with a
   2D box by Hungarian assignment on ``1 - IoU`` per camera (class-group mismatch adds a penalty);
2. ``class_fix``: take the class of a confident paired 2D box (truck / bus / car, cyclist / pedestrian);
3. ``lift``: for confident unpaired 2D boxes, cluster the non-ground LiDAR points in the frustum, keep the nearest
   dense cluster and fit an L-shape box grown to the class size;
4. ``score``: noisy-OR of 3D and 2D scores for pairs; 3D score times a penalty for boxes clearly in view without 2D
   support; unchanged out of view;
5. ``filter``: drop boxes below a combined score;
6. ``yaw_fix``: track the boxes (with ego poses) and turn a box by pi when it points against its motion.

All boxes are vehicle-frame dicts ``{x, y, z, len, wid, hgt, yaw, cls, score}``.
"""
from __future__ import annotations

import copy
import math

import numpy as np

from .detections import CLASS_NAMES, image_rect, rect_iou
from .ground import plane_z, ransac_ground
from .hungarian import hungarian
from .icp import to_world
from .perception import dbscan, fit_lshape, points_in_box
from .project import make_camera, project_points
from .tracking import track_sequence

CLASS_SIZES = {1: (4.5, 1.9, 1.6), 2: (7.5, 2.5, 3.0), 3: (11.0, 2.8, 3.2), 4: (1.8, 0.7, 1.7), 5: (0.7, 0.7, 1.75)}

FUSION_DEFAULTS = {
    "steps": {"match": True, "class_fix": True, "lift": True, "score": True, "filter": True, "yaw_fix": True},
    "match": {"min_iou": 0.3, "center_in": True, "min_center_iou": 0.1, "group_penalty": 0.5, "min_rect_area": 16, "steps": 8},
    "class_fix": {"min_score_2d": 0.5, "within_group_only": True},
    "lift": {"min_score_2d": 0.5, "max_range": 60, "h_min": 0.25, "h_max": 3.5, "shrink": 0.05, "min_points": 5, "eps": 0.6,
             "cluster_min_pts": 3, "dense_ratio": 0.3, "max_grow": 1.8, "max_tall": 1.6, "min_coverage": 0.3, "explained_ratio": 0.5,
             "dedupe_dist": 1.5, "score_factor": 0.8, "box_margin": 0.3, "ground": {"iters": 100, "dist": 0.15, "seed": 1, "max_range": 30}},
    "score": {"unmatched_factor": 0.5, "max_range": 50, "min_rect_height": 20},
    "filter": {"min_score": 0.3},
    "yaw": {"mode": "motion", "min_speed": 1.5, "min_frames": 2, "window": 2, "max_dt": 3.0, "min_track_length": 3, "classes": (1, 2, 3, 4, 5), "tracker": {}},
}


def _wrap(a):
    a = math.fmod(a + math.pi, 2 * math.pi)
    if a < 0:
        a += 2 * math.pi
    return a - math.pi


def class_group(c):
    return "vehicle" if 1 <= c <= 3 else "vru" if c in (4, 5) else "none"


def merge_options(base, over):
    """Deep merge of dicts (other values replace)."""
    out = copy.deepcopy(base)
    for k, v in (over or {}).items():
        out[k] = merge_options(base[k], v) if isinstance(v, dict) and isinstance(base.get(k), dict) else v
    return out


def cameras_from_calib(calib, axes):
    """Camera models for every camera of a parsed calibration."""
    return {name: make_camera(calib["cameras"][name], axes) for name in sorted(calib["cameras"])}


def match_boxes(boxes, dets2d, cameras, **o):
    """Pair 3D boxes with 2D boxes camera by camera.

    Returns:
        ``{"pairs": [{box, cam, det, iou}], "rects": [{cam: rect}], "best": [pair or None], "matched2d": {cam: [bool]}}``.
    """
    m = dict(FUSION_DEFAULTS["match"])
    m.update(o)
    rects = [{} for _ in boxes]
    pairs, matched2d = [], {}
    for name in sorted(cameras):
        cam = cameras[name]
        dets = (dets2d or {}).get(name) or []
        matched2d[name] = [False] * len(dets)
        rows = []
        for i, b in enumerate(boxes):
            r = image_rect(cam, b, steps=m["steps"], min_area=m["min_rect_area"])
            if r is not None:
                rects[i][name] = r
                rows.append(i)
        if not rows or not dets:
            continue
        iou_m = [[rect_iou(rects[i][name]["xyxy"], d["xyxy"]) for d in dets] for i in rows]
        cost = []
        for a, i in enumerate(rows):
            row = []
            for j, d in enumerate(dets):
                iou = iou_m[a][j]
                ok = iou >= m["min_iou"]
                if not ok and m["center_in"] and iou >= m["min_center_iou"]:
                    r, q = rects[i][name]["xyxy"], d["xyxy"]
                    rc, qc = ((r[0] + r[2]) / 2, (r[1] + r[3]) / 2), ((q[0] + q[2]) / 2, (q[1] + q[3]) / 2)
                    ok = r[0] <= qc[0] <= r[2] and r[1] <= qc[1] <= r[3] and q[0] <= rc[0] <= q[2] and q[1] <= rc[1] <= q[3]
                row.append(1 - iou + (m["group_penalty"] if class_group(boxes[i]["cls"]) != class_group(d["cls"]) else 0) if ok else math.inf)
            cost.append(row)
        for a, j in hungarian(cost)["pairs"]:
            pairs.append({"box": rows[a], "cam": name, "det": j, "iou": iou_m[a][j]})
            matched2d[name][j] = True
    best = [None] * len(boxes)
    for p in pairs:
        if best[p["box"]] is None or p["iou"] > best[p["box"]]["iou"]:
            best[p["box"]] = p
    return {"pairs": pairs, "rects": rects, "best": best, "matched2d": matched2d}


def lift_box(xyz, uv, valid, obj_mask, explained, d, ground, L):
    """Lift one 2D box to 3D from the LiDAR points of its frustum. Returns ``(box or None, reason, points)``."""
    x1, y1, x2, y2 = d["xyxy"]
    sx, sy = (x2 - x1) * L["shrink"], (y2 - y1) * L["shrink"]
    with np.errstate(invalid="ignore"):
        mask = obj_mask & valid & (uv[:, 0] >= x1 + sx) & (uv[:, 0] <= x2 - sx) & (uv[:, 1] >= y1 + sy) & (uv[:, 1] <= y2 - sy)
    cnt = int(mask.sum())
    if cnt < L["min_points"]:
        return None, "no_points", cnt
    cl = dbscan(xyz, mask, eps=L["eps"], min_pts=L["cluster_min_pts"], min_cluster=L["min_points"])
    if not cl["n"]:
        return None, "no_cluster", cnt
    p = np.asarray(xyz, np.float32).reshape(-1, 3).astype(np.float64)
    info, largest = [], 0
    for k in range(cl["n"]):
        idx = cl["members"][k]
        rng = float(np.sum(np.hypot(p[idx, 0], p[idx, 1])))
        info.append((rng / len(idx), k, len(idx)))
        largest = max(largest, len(idx))
    info.sort(key=lambda t: (t[0], t[1]))
    need = max(L["min_points"], L["dense_ratio"] * largest)
    k = next(t[1] for t in info if t[2] >= need)
    idx = cl["members"][k]
    if explained is not None and int(explained[idx].sum()) > L["explained_ratio"] * len(idx):
        return None, "explained", len(idx)
    us = uv[idx, 0]
    if float(us.max() - us.min()) < L["min_coverage"] * (x2 - x1):
        return None, "narrow", len(idx)
    zmax = float(p[idx, 2].max())
    f = fit_lshape(p[idx, 0], p[idx, 1])
    prior = CLASS_SIZES.get(d["cls"], CLASS_SIZES[1])
    if f["len"] > prior[0] * L["max_grow"] or f["wid"] > max(prior[1], prior[0]) * L["max_grow"]:
        return None, "too_big", len(idx)
    cx, cy = f["x"], f["y"]
    ux, uy = math.cos(f["yaw"]), math.sin(f["yaw"])
    ln, wd = max(f["len"], prior[0]), max(f["wid"], prior[1])
    su = 1 if ux * cx + uy * cy >= 0 else -1
    sv = 1 if -uy * cx + ux * cy >= 0 else -1
    cx, cy = (cx + su * ux * (ln - f["len"]) / 2 + sv * -uy * (wd - f["wid"]) / 2,
              cy + su * uy * (ln - f["len"]) / 2 + sv * ux * (wd - f["wid"]) / 2)
    zg = plane_z(ground, cx, cy)
    measured = zmax - zg
    if measured > L["max_tall"] * prior[2] + 0.5:
        return None, "too_tall", len(idx)
    hg = measured if measured >= 0.5 * prior[2] else prior[2]
    box = {"x": cx, "y": cy, "z": zg + hg / 2, "len": ln, "wid": wd, "hgt": hg, "yaw": f["yaw"], "cls": d["cls"], "name": CLASS_NAMES[d["cls"]],
           "score": d["score"] * L["score_factor"], "score2d": d["score"], "src": "lift", "points": len(idx)}
    return box, "ok", len(idx)


def fuse_frame(boxes3d=None, dets2d=None, xyz=None, ground=None, cameras=None, **opts):
    """Fuse one frame. Returns ``{"boxes", "stats", "match"}`` (see the module docstring)."""
    o = merge_options(FUSION_DEFAULTS, opts)
    cameras = cameras or {}
    dets2d = dets2d or {}
    boxes = []
    for b in boxes3d or []:
        nb = dict(b)
        s = b.get("score", 1.0)
        nb.update(score=s, score3d=s, src=b.get("src", "3d"))
        boxes.append(nb)
    stats = {"input3d": len(boxes), "input2d": sum(len(v or []) for v in dets2d.values()), "match": None, "class_fix": None,
             "lift": None, "score": None, "filter": None}
    st = o["steps"]
    m = None
    if st["match"] and cameras:
        m = match_boxes(boxes, dets2d, cameras, **o["match"])
        for i, b in enumerate(boxes):
            b["in_view"] = bool(m["rects"][i])
            b["in_view_tall"] = any(q["xyxy"][3] - q["xyxy"][1] >= o["score"]["min_rect_height"] and not q["truncated"] for q in m["rects"][i].values())
            p = m["best"][i]
            if p:
                d = dets2d[p["cam"]][p["det"]]
                b.update(cam=p["cam"], iou2d=p["iou"], score2d=d["score"], cls2d=d["cls"])
        stats["match"] = {"visible3d": sum(b["in_view"] for b in boxes), "pairs": len(m["pairs"]), "matched3d": sum(p is not None for p in m["best"]),
                          "matched2d": sum(sum(v) for v in m["matched2d"].values())}
    if st["class_fix"] and m:
        changes, changed = {}, 0
        for b in boxes:
            if "cls2d" not in b or b["score2d"] < o["class_fix"]["min_score_2d"] or b["cls2d"] == b["cls"]:
                continue
            if o["class_fix"]["within_group_only"] and class_group(b["cls"]) != class_group(b["cls2d"]):
                continue
            key = f"{CLASS_NAMES.get(b['cls'], b['cls'])}->{CLASS_NAMES[b['cls2d']]}"
            changes[key] = changes.get(key, 0) + 1
            b["cls3d"], b["cls"], b["name"] = b["cls"], b["cls2d"], CLASS_NAMES[b["cls2d"]]
            changed += 1
        stats["class_fix"] = {"changed": changed, "changes": changes}
    if st["lift"] and m and xyz is not None:
        L = o["lift"]
        p = np.asarray(xyz, np.float32).reshape(-1, 3)
        g = ground if ground is not None else ransac_ground(p, **L["ground"])
        if g.get("height") is not None:
            h = np.asarray(g["height"], np.float64)
        else:
            pd = p.astype(np.float64)
            h = pd[:, 2] - plane_z(g, pd[:, 0], pd[:, 1])
        pd = p.astype(np.float64)
        obj = (pd[:, 0] ** 2 + pd[:, 1] ** 2 <= L["max_range"] ** 2) & (h >= L["h_min"]) & (h <= L["h_max"])
        explained = np.zeros(len(p), bool)
        for b in boxes:
            explained |= points_in_box(p, b, margin=L["box_margin"])
        s = {"candidates": 0, "lifted": 0, "no_points": 0, "no_cluster": 0, "explained": 0, "narrow": 0, "too_big": 0, "too_tall": 0, "duplicate": 0}
        lifted = []
        for name in sorted(cameras):
            dets = dets2d.get(name) or []
            cand = [j for j in range(len(dets)) if not m["matched2d"][name][j] and dets[j]["score"] >= L["min_score_2d"]]
            if not cand:
                continue
            uv, _, valid = project_points(cameras[name], p)
            for j in cand:
                s["candidates"] += 1
                box, reason, _ = lift_box(p, uv, valid, obj, explained, dets[j], g, L)
                if box is None:
                    s[reason] += 1
                    continue
                if any(math.hypot(b["x"] - box["x"], b["y"] - box["y"]) < L["dedupe_dist"] for b in boxes + lifted):
                    s["duplicate"] += 1
                    continue
                box.update(cam=name, det=j, in_view=True)
                lifted.append(box)
                explained |= points_in_box(p, box, margin=L["box_margin"])
        s["lifted"] = len(lifted)
        boxes = boxes + lifted
        stats["lift"] = s
    if st["score"] and m:
        S = o["score"]
        boosted = penalised = unchanged = 0
        for b in boxes:
            if b["src"] == "lift":
                continue
            if "score2d" in b:
                b["score"] = 1 - (1 - b["score3d"]) * (1 - b["score2d"])
                boosted += 1
            elif b.get("in_view_tall") and math.hypot(b["x"], b["y"]) <= S["max_range"]:
                b["score"] = b["score3d"] * S["unmatched_factor"]
                penalised += 1
            else:
                unchanged += 1
        stats["score"] = {"boosted": boosted, "penalised": penalised, "unchanged": unchanged}
    if st["filter"]:
        before, removed_by = len(boxes), {}
        kept = []
        for b in boxes:
            if b["score"] >= o["filter"]["min_score"]:
                kept.append(b)
            else:
                removed_by[b["src"]] = removed_by.get(b["src"], 0) + 1
        boxes = kept
        stats["filter"] = {"removed": before - len(boxes), "removed_by_src": removed_by}
    stats["output"] = len(boxes)
    return {"boxes": boxes, "stats": stats, "match": m}


def _local_velocity(obs, j, Y):
    sel = [obs[a] for a in range(max(0, j - Y["window"]), min(len(obs) - 1, j + Y["window"]) + 1)
           if obs[a]["segment"] == obs[j]["segment"] and abs(obs[a]["t"] - obs[j]["t"]) <= Y["max_dt"]]
    if len(sel) < max(2, Y["min_frames"]):
        return None
    mt = sum(s["t"] for s in sel) / len(sel)
    mx = sum(s["wx"] for s in sel) / len(sel)
    my = sum(s["wy"] for s in sel) / len(sel)
    stt = stx = sty = 0.0
    for s in sel:
        dt = s["t"] - mt
        stt += dt * dt
        stx += dt * (s["wx"] - mx)
        sty += dt * (s["wy"] - my)
    if stt <= 1e-9:
        return None
    return stx / stt, sty / stt, len(sel)


def track_motion(frames, poses=None, **o):
    """Track boxes and measure each box's motion. Returns ``{"tracked", "motion", "tracks"}``.

    ``frames`` is a list of ``{"t", "boxes"}`` (vehicle frame, t in seconds); ``poses`` are ego poses (world).
    """
    Y = dict(FUSION_DEFAULTS["yaw"])
    Y.update(o)
    ps = [dict({"segment": 0}, **p) for p in poses] if poses is not None else None
    tracked = track_sequence([{"t": f["t"], "boxes": f["boxes"]} for f in frames], poses=ps, **(Y.get("tracker") or {}))
    tracks = {}
    for k, f in enumerate(frames):
        for i, tid in enumerate(tracked["frames"][k]["ids"]):
            b = f["boxes"][i]
            w = to_world(ps[k], b) if ps is not None else b
            tracks.setdefault(tid, []).append({"k": k, "i": i, "t": f["t"], "wx": w["x"], "wy": w["y"], "wyaw": w["yaw"],
                                               "segment": ps[k]["segment"] if ps is not None else 0})
    motion = [[None] * len(f["boxes"]) for f in frames]
    for tid, obs in tracks.items():
        for j, ob in enumerate(obs):
            v = _local_velocity(obs, j, Y)
            if v:
                motion[ob["k"]][ob["i"]] = {"id": tid, "vx": v[0], "vy": v[1], "speed": math.hypot(v[0], v[1]), "world_yaw": ob["wyaw"], "n": v[2], "track_length": len(obs)}
            else:
                motion[ob["k"]][ob["i"]] = {"id": tid, "vx": 0.0, "vy": 0.0, "speed": 0.0, "world_yaw": ob["wyaw"], "n": 0, "track_length": len(obs)}
    return {"tracked": tracked, "motion": motion, "tracks": tracks}


def fix_yaw_by_motion(frames, poses=None, **o):
    """Turn boxes by pi when they disagree with their track (twin of ``fixYawByMotion``).

    ``mode="motion"`` (default): reference = direction of motion, moving boxes only (needs good ego poses).
    ``mode="majority"``: reference = score-weighted majority heading of the track (tracks >= ``min_track_length``).
    ``mode="both"``: majority, replaced by the motion direction for moving boxes.

    Returns:
        ``{"frames": [[box]], "stats": {"boxes", "moving", "majority", "flipped", "tracks", "relative"}}``.
    """
    Y = dict(FUSION_DEFAULTS["yaw"])
    Y.update(o)
    tm = track_motion(frames, poses=poses, **o)
    motion = tm["motion"]
    ref = [[None] * len(f["boxes"]) for f in frames]
    majority = 0
    if Y["mode"] in ("majority", "both"):
        for obs in tm["tracks"].values():
            if len(obs) < Y["min_track_length"]:
                continue
            sc = lambda ob: frames[ob["k"]]["boxes"][ob["i"]].get("score", 1.0)  # noqa: E731
            best = obs[0]
            for ob in obs:
                if sc(ob) > sc(best):
                    best = ob
            r = best["wyaw"]
            vote = sum((1 if abs(_wrap(ob["wyaw"] - r)) <= math.pi / 2 else -1) * sc(ob) for ob in obs)
            if vote < 0:
                r = _wrap(r + math.pi)
            for ob in obs:
                ref[ob["k"]][ob["i"]] = r
                majority += 1
    moving = flipped = total = 0
    out = []
    for k, f in enumerate(frames):
        fr = []
        for i, b in enumerate(f["boxes"]):
            total += 1
            mo = motion[k][i]
            nb = dict(b)
            if mo is not None:
                nb["track_id"], nb["speed"] = mo["id"], mo["speed"]
                if b["cls"] in Y["classes"]:
                    r = None if Y["mode"] == "motion" else ref[k][i]
                    if Y["mode"] != "majority" and mo["n"] >= Y["min_frames"] and mo["speed"] >= Y["min_speed"]:
                        r = math.atan2(mo["vy"], mo["vx"])
                        moving += 1
                    if r is not None and abs(_wrap(mo["world_yaw"] - r)) > math.pi / 2:
                        nb["yaw"] = _wrap(b["yaw"] + math.pi)
                        nb["yaw_flipped"] = True
                        flipped += 1
            fr.append(nb)
        out.append(fr)
    return {"frames": out, "stats": {"boxes": total, "moving": moving, "majority": majority, "flipped": flipped,
                                     "tracks": len(tm["tracks"]), "relative": poses is None}}


def _add(acc, s):
    if s is None:
        return acc
    if isinstance(s, bool):
        return s
    if isinstance(s, (int, float)):
        return (acc or 0) + s
    out = acc if isinstance(acc, dict) else {}
    for k, v in s.items():
        out[k] = _add(out.get(k), v)
    return out


def fuse(frames, cameras=None, poses=None, **opts):
    """Fuse a sequence: :func:`fuse_frame` per frame, then :func:`fix_yaw_by_motion`.

    Args:
        frames: List of ``{"t", "boxes3d", "dets2d", "xyz", "ground"?}`` in time order (t in seconds).
        cameras: Camera models by name (:func:`cameras_from_calib`).
        poses: Ego poses (world), one per frame, for the yaw step.
        **opts: Overrides of :data:`FUSION_DEFAULTS` (e.g. ``steps={"lift": False}``).

    Returns:
        ``{"frames": [{"boxes", "stats"}], "stats"}``.
    """
    o = merge_options(FUSION_DEFAULTS, opts)
    per = [fuse_frame(boxes3d=f.get("boxes3d"), dets2d=f.get("dets2d"), xyz=f.get("xyz"), ground=f.get("ground"), cameras=cameras,
                      **dict(opts, steps=o["steps"])) for f in frames]
    stats = {}
    for p in per:
        stats = _add(stats, p["stats"])
    if o["steps"]["yaw_fix"]:
        y = fix_yaw_by_motion([{"t": f["t"], "boxes": per[k]["boxes"]} for k, f in enumerate(frames)], poses=poses, **o["yaw"])
        for k, b in enumerate(y["frames"]):
            per[k]["boxes"] = b
        stats["yaw_fix"] = y["stats"]
    else:
        stats["yaw_fix"] = None
    return {"frames": [{"boxes": p["boxes"], "stats": p["stats"]} for p in per], "stats": stats}
