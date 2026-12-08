"""Label-free quality checks of a detection sequence, and ``evaluate`` against labels (twin of
``src/perception/selfcheck.js``).

Without labels a team can still measure: track stability (track count, mean length, one-frame tracks, new ids per
frame, fragmentation), heading flips against the direction of motion and heading jitter, 2D-3D agreement, per-class
counts per frame, and frame-to-frame consistency (share of boxes that reappear after ego motion).
"""
from __future__ import annotations

import math

from .detections import CLASS_NAMES
from .fusion import FUSION_DEFAULTS, match_boxes, track_motion
from .icp import to_world
from .perception import evaluate_detections

SELFCHECK_DEFAULTS = {"min_speed": 1.5, "min_frames": 2, "window": 2, "max_dt": 3.0, "yaw_classes": (1, 2, 3, 4, 5),
                      "frag_gap": 3, "frag_dist": 3.0, "persist_dist": 2.0, "tracker": {}, "match": {}}


def _wrap(a):
    a = math.fmod(a + math.pi, 2 * math.pi)
    if a < 0:
        a += 2 * math.pi
    return a - math.pi


def _axis_diff(a, b):
    d = abs(_wrap(a - b))
    return math.pi - d if d > math.pi / 2 else d


def _mean(a):
    return sum(a) / len(a) if a else 0.0


def _std(a):
    if len(a) < 2:
        return 0.0
    m = _mean(a)
    return math.sqrt(sum((v - m) ** 2 for v in a) / len(a))


def self_check(frames, poses=None, cameras=None, **opts):
    """Label-free report.

    Args:
        frames: List of ``{"t", "boxes", "dets2d"?}`` (vehicle frame, t in seconds).
        poses: Ego poses (world), one per frame; without them motion is relative to the ego vehicle.
        cameras: Camera models (for 2D-3D agreement).
        **opts: Overrides of :data:`SELFCHECK_DEFAULTS`.

    Returns:
        ``{"frames", "boxes", "tracks", "yaw", "agreement", "class_counts", "consistency", "relative"}``.
    """
    o = dict(SELFCHECK_DEFAULTS)
    o.update(opts)
    ps = [dict({"segment": 0}, **p) for p in poses] if poses is not None else None
    nF = len(frames)
    nboxes = sum(len(f["boxes"]) for f in frames)
    tm = track_motion(frames, poses=ps, window=o["window"], min_frames=o["min_frames"], max_dt=o["max_dt"], tracker=o["tracker"])
    motion, tracks = tm["motion"], tm["tracks"]

    lens = [len(obs) for obs in tracks.values()]
    births = [0] * nF
    for obs in tracks.values():
        births[obs[0]["k"]] += 1
    starts = [obs[0] for obs in tracks.values()]
    fragments = 0
    for obs in tracks.values():
        end = obs[-1]
        if len(obs) < 2 or end["k"] >= nF - 1:
            continue
        mo = motion[end["k"]][end["i"]]
        for s in starts:
            if s["k"] <= end["k"] or s["k"] > end["k"] + o["frag_gap"] or s["segment"] != end["segment"]:
                continue
            if frames[s["k"]]["boxes"][s["i"]]["cls"] != frames[end["k"]]["boxes"][end["i"]]["cls"]:
                continue
            dt = s["t"] - end["t"]
            px = end["wx"] + (mo["vx"] if mo else 0) * dt
            py = end["wy"] + (mo["vy"] if mo else 0) * dt
            if math.hypot(s["wx"] - px, s["wy"] - py) <= o["frag_dist"]:
                fragments += 1
                break
    track_stats = {"count": len(tracks), "mean_length": _mean(lens), "singleton_rate": (sum(1 for v in lens if v == 1) / len(lens)) if lens else 0.0,
                   "churn": _mean(births[1:]) if nF > 1 else 0.0,
                   "churn_per_box": (sum(births[1:]) / max(1, nboxes - len(frames[0]["boxes"]))) if nboxes else 0.0,
                   "fragments": fragments, "fragment_rate": fragments / len(tracks) if tracks else 0.0}

    moving = flips = 0
    for k, f in enumerate(frames):
        for i, b in enumerate(f["boxes"]):
            mo = motion[k][i]
            if mo is None or b["cls"] not in o["yaw_classes"] or mo["n"] < o["min_frames"] or mo["speed"] < o["min_speed"]:
                continue
            moving += 1
            if abs(_wrap(mo["world_yaw"] - math.atan2(mo["vy"], mo["vx"]))) > math.pi / 2:
                flips += 1
    jit = [_axis_diff(obs[j]["wyaw"], obs[j - 1]["wyaw"]) for obs in tracks.values() for j in range(1, len(obs)) if obs[j]["segment"] == obs[j - 1]["segment"]]
    yaw = {"moving": moving, "flips": flips, "flip_rate": flips / moving if moving else 0.0, "jitter_deg": math.degrees(_mean(jit))}

    agreement = None
    if cameras and any(f.get("dets2d") for f in frames):
        vis = m3 = n2 = m2 = same = 0
        for f in frames:
            if not f.get("dets2d"):
                continue
            m = match_boxes(f["boxes"], f["dets2d"], cameras, **dict(FUSION_DEFAULTS["match"], **o["match"]))
            vis += sum(1 for r in m["rects"] if r)
            m3 += sum(1 for p in m["best"] if p)
            same += sum(1 for i, p in enumerate(m["best"]) if p and f["dets2d"][p["cam"]][p["det"]]["cls"] == f["boxes"][i]["cls"])
            for name in cameras:
                n2 += len(f["dets2d"].get(name) or [])
                m2 += sum(m["matched2d"].get(name, []))
        agreement = {"visible3d": vis, "matched3d": m3, "rate3d": m3 / vis if vis else 0.0, "dets2d": n2, "matched2d": m2,
                     "rate2d": m2 / n2 if n2 else 0.0, "class_agreement": same / m3 if m3 else 0.0}

    names = [CLASS_NAMES[c] for c in range(1, 6)] + ["unknown"]
    per_frame = []
    for f in frames:
        c = {n: 0 for n in names}
        for b in f["boxes"]:
            c[CLASS_NAMES.get(b["cls"], "unknown")] += 1
        per_frame.append(c)
    class_counts = {"per_frame": per_frame, "mean": {n: _mean([c[n] for c in per_frame]) for n in names},
                    "std": {n: _std([c[n] for c in per_frame]) for n in names}}

    kept = considered = 0
    dN = []
    for k in range(nF - 1):
        dN.append(abs(len(frames[k + 1]["boxes"]) - len(frames[k]["boxes"])))
        if ps is not None and ps[k]["segment"] != ps[k + 1]["segment"]:
            continue
        A = [to_world(ps[k], b) if ps is not None else b for b in frames[k]["boxes"]]
        B = [to_world(ps[k + 1], b) if ps is not None else b for b in frames[k + 1]["boxes"]]
        dt = frames[k + 1]["t"] - frames[k]["t"]
        for i, a in enumerate(A):
            considered += 1
            mo = motion[k][i]
            px = a["x"] + (mo["vx"] if mo else 0) * dt
            py = a["y"] + (mo["vy"] if mo else 0) * dt
            if any(b["cls"] == a["cls"] and math.hypot(b["x"] - px, b["y"] - py) <= o["persist_dist"] for b in B):
                kept += 1
    counts = [len(f["boxes"]) for f in frames]
    consistency = {"persistence": kept / considered if considered else 0.0, "mean_count_change": _mean(dN), "count_mean": _mean(counts), "count_std": _std(counts)}
    return {"frames": nF, "boxes": nboxes, "tracks": track_stats, "yaw": yaw, "agreement": agreement, "class_counts": class_counts,
            "consistency": consistency, "relative": ps is None}


def evaluate(dets, labels, max_dist: float = 2.0, min_iou: float = 0.0, max_range: float = math.inf, yaw_classes=(1, 2, 3, 4), min_speed: float = 1.5):
    """Score detections per frame against labels (class-agnostic matching, see ``evaluate_detections``).

    Returns:
        ``{"tp", "fp", "fn", "precision", "recall", "f1", "mean_iou", "class_accuracy", "per_class", "yaw_checked", "yaw_flips",
        "flip_rate", "moving_checked", "moving_flips", "flip_rate_moving", "per_frame"}``.
    """
    tp = fp = fn = 0
    iou_sum = 0.0
    cls_ok = yc = yf = mc = mf = 0
    per_class, per_frame = {}, []
    for k in range(min(len(dets), len(labels))):
        D, G = dets[k] or [], labels[k] or []
        e = evaluate_detections(D, G, max_dist=max_dist, min_iou=min_iou, max_range=max_range)
        tp += len(e["tp"])
        fp += len(e["fp"])
        fn += len(e["fn"])
        per_frame.append({"tp": len(e["tp"]), "fp": len(e["fp"]), "fn": len(e["fn"])})
        for j in e["fn"]:
            per_class.setdefault(CLASS_NAMES.get(G[j]["cls"], "unknown"), {"gt": 0, "tp": 0})["gt"] += 1
        for m in e["tp"]:
            d, g = D[m["det"]], G[m["gt"]]
            pc = per_class.setdefault(CLASS_NAMES.get(g["cls"], "unknown"), {"gt": 0, "tp": 0})
            pc["gt"] += 1
            pc["tp"] += 1
            iou_sum += m["iou"]
            cls_ok += d["cls"] == g["cls"]
            if g["cls"] not in yaw_classes:
                continue
            flip = abs(_wrap(d["yaw"] - g["yaw"])) > math.pi / 2
            yc += 1
            yf += flip
            sp = g.get("speed")
            if sp is None and isinstance(g.get("world"), dict) and "vx" in g["world"]:
                sp = math.hypot(g["world"]["vx"], g["world"]["vy"])
            if sp is not None and sp >= min_speed:
                mc += 1
                mf += flip
    for v in per_class.values():
        v["recall"] = v["tp"] / v["gt"] if v["gt"] else 0.0
    p = tp / (tp + fp) if tp + fp else 0.0
    r = tp / (tp + fn) if tp + fn else 0.0
    return {"tp": tp, "fp": fp, "fn": fn, "precision": p, "recall": r, "f1": 2 * p * r / (p + r) if p + r else 0.0,
            "mean_iou": iou_sum / tp if tp else 0.0, "class_accuracy": cls_ok / tp if tp else 0.0, "per_class": per_class,
            "yaw_checked": yc, "yaw_flips": yf, "flip_rate": yf / yc if yc else 0.0, "moving_checked": mc, "moving_flips": mf,
            "flip_rate_moving": mf / mc if mc else 0.0, "per_frame": per_frame}
