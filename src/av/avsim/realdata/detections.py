"""Readers and writers for detection files made outside av-sim (twin of ``src/data/detections.js``).

3D boxes (e.g. from a PointPillars prelabel tool), any of:

1. ``{"meta": {...}, "frames": {"s02f07": [box, ...]}}`` -- ``sNNfII`` is sequence NN, frame II (index into the
   time-sorted LiDAR files of that sequence);
2. the same without the ``frames`` wrapper;
3. ``{"version": 1, "axes": "once", "frames": {"<ms>": [box, ...]}}`` (generic, per timestamp);
4. one file per frame, ``{"frame": "s02f07", "frame_id": "<ms>", "cuboids": [box, ...]}``;
5. a folder of text files ``<ms>.txt`` / ``sNNfII.txt`` with ``x y z l w h yaw class [score]`` per line.

A box is ``{x, y, z, length|l|len, width|w|wid, height|h|hgt, yaw, label|cls, score}`` in the sensor frame of the
files (``"once"``: +x left, +y rear, z up, z = box centre, yaw CCW from +x). Boxes are returned in the vehicle frame
(x forward, y left, z up).

2D boxes: ``{"version": 1, "frames": {"<ms>": {"cam01": [{"xyxy": [x1, y1, x2, y2], "cls": "car", "score": 0.9}]}}}``
in pixels of the original (distorted) image. COCO names map to the five classes.

Class ids: 1 Car, 2 Truck, 3 Bus, 4 Cyclist, 5 Pedestrian (0 unknown).
"""
from __future__ import annotations

import json
import math
import os
import re

from .jsrng import JsRng
from .once import box_to_sensor, box_to_vehicle, resolve_axes, stamp_of
from .project import project_box

CLASS_NAMES = {1: "Car", 2: "Truck", 3: "Bus", 4: "Cyclist", 5: "Pedestrian"}
CLASS_ALIASES = {
    "car": 1, "vehicle": 1, "van": 1, "suv": 1,
    "truck": 2, "lorry": 2,
    "bus": 3,
    "cyclist": 4, "bicycle": 4, "bike": 4, "motorcycle": 4, "motorbike": 4, "motorcyclist": 4, "rider": 4, "scooter": 4,
    "pedestrian": 5, "person": 5, "people": 5, "ped": 5,
}
_FRAME = re.compile(r"^s(\d{1,3})f(\d{1,4})$")


def class_id(c) -> int:
    """Class id (1..5) from a name (any case, COCO accepted) or number; 0 when unknown."""
    if isinstance(c, bool):
        return 0
    if isinstance(c, (int, float)):
        return int(c) if float(c).is_integer() and 1 <= c <= 5 else 0
    if not isinstance(c, str):
        return 0
    s = c.strip().lower()
    if s.isdigit():
        return class_id(int(s))
    return CLASS_ALIASES.get(s, 0)


def parse_frame_name(name):
    """``"s02f07"`` (also ``.../s02f07.txt``) -> ``{"seq": 2, "index": 7}`` or None."""
    stem = re.split(r"[\\/]", str(name))[-1]
    stem = re.sub(r"\.(prelabel\.json|json|txt)$", "", stem, flags=re.I)
    if stem.endswith("_pcd"):
        stem = stem[:-4]
    m = _FRAME.match(stem)
    return {"seq": int(m.group(1)), "index": int(m.group(2))} if m else None


def sequence_number(s):
    """``3``, ``"3"``, ``"sequence_03"`` or a path ending in it -> 3 (None if absent)."""
    if s is None:
        return None
    if isinstance(s, int):
        return s
    m = re.search(r"(\d+)\s*$", str(s).rstrip("/\\"))
    return int(m.group(1)) if m else None


def _pick(o, keys):
    for k in keys:
        if o.get(k) is not None:
            return o[k]
    return None


def _num(v):
    try:
        f = float(v)
    except (TypeError, ValueError):
        return math.nan
    return f


def _norm_box3d(r, axes, default_score):
    ln, wd, hg = _num(_pick(r, ["len", "length", "l", "dx"])), _num(_pick(r, ["wid", "width", "w", "dy"])), _num(_pick(r, ["hgt", "height", "h", "dz"]))
    v = [_num(r.get("x")), _num(r.get("y")), _num(r.get("z")), ln, wd, hg, _num(r.get("yaw"))]
    if not all(math.isfinite(x) for x in v):
        return None
    raw_cls = _pick(r, ["cls", "label", "class", "name", "type", "pp_cls"])
    cls = class_id(raw_cls)
    sc = _num(_pick(r, ["score", "confidence", "conf"]))
    b = box_to_vehicle({"x": v[0], "y": v[1], "z": v[2], "len": ln, "wid": wd, "hgt": hg, "yaw": v[6]}, axes)
    out = {"x": b["x"], "y": b["y"], "z": b["z"], "len": ln, "wid": wd, "hgt": hg, "yaw": b["yaw"], "cls": cls,
           "name": CLASS_NAMES[cls] if cls else str(raw_cls if raw_cls is not None else "unknown"),
           "score": sc if math.isfinite(sc) else default_score, "src": "3d"}
    if "pp_cls" in r:
        out["pp_cls"] = r["pp_cls"]
    if "npts" in r:
        out["npts"] = r["npts"]
    return out


def parse_detection_text(text: str):
    """Label-style text ``x y z l w h yaw class [score]`` -> raw sensor-frame box dicts."""
    out = []
    for raw in str(text).splitlines():
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        t = re.split(r"[\s,]+", line)
        if len(t) < 7:
            continue
        v = [_num(x) for x in t[:7]]
        if not all(math.isfinite(x) for x in v):
            continue
        r = {"x": v[0], "y": v[1], "z": v[2], "len": v[3], "wid": v[4], "hgt": v[5], "yaw": v[6], "cls": t[7] if len(t) > 7 else 1}
        if len(t) > 8 and math.isfinite(_num(t[8])):
            r["score"] = _num(t[8])
        out.append(r)
    return out


def _is_stamp(k) -> bool:
    return bool(re.fullmatch(r"\d+", str(k)))


def _read_input(inp):
    """Path (file or folder), JSON text, dict -> dict (folder -> {relative path: text})."""
    if isinstance(inp, dict):
        return inp
    s = str(inp)
    if s.lstrip().startswith("{"):
        return json.loads(s)
    if os.path.isdir(s):
        files = {}
        for root, _, names in os.walk(s):
            for n in sorted(names):
                if n.lower().endswith((".txt", ".json")):
                    p = os.path.join(root, n)
                    with open(p, encoding="utf-8") as f:
                        files[os.path.relpath(p, s).replace(os.sep, "/")] = f.read()
        return files
    with open(s, encoding="utf-8") as f:
        return json.load(f)


def _collect3d(inp):
    if isinstance(inp, str):
        inp = json.loads(inp) if inp.lstrip().startswith("{") else _read_input(inp)
    if not isinstance(inp, dict):
        raise ValueError("detections: expected JSON text, a dict or a path")
    keys = list(inp)
    if keys and all(re.search(r"\.(txt|json)$", k, re.I) for k in keys) and all(isinstance(inp[k], str) for k in keys):
        entries, fmt = [], "txt-folder"
        for k in sorted(keys):
            if k.lower().endswith(".txt"):
                fn = parse_frame_name(k)
                name = re.split(r"[\\/]", k)[-1][:-4] if fn else None
                entries.append({"key": k, "stamp": None if fn else stamp_of(k), "name": name, "boxes": parse_detection_text(inp[k])})
            else:
                fmt = "json-folder"
                entries.extend(dict(e, from_json=True) for e in _collect3d(json.loads(inp[k]))["entries"])
        # A tool may write both ``<frame>.prelabel.json`` (with scores) and ``<frame>.txt``: keep the JSON.
        key = lambda e: e["name"] or str(e["stamp"])  # noqa: E731
        from_json = {key(e) for e in entries if e.get("from_json")}
        entries = [e for e in entries if e.get("from_json") or key(e) not in from_json]
        return {"format": fmt, "entries": entries, "meta": {}, "axes": None}
    if isinstance(inp.get("cuboids"), list):
        name = str(inp["frame"]) if inp.get("frame") is not None else None
        fid = str(inp["frame_id"]) if inp.get("frame_id") is not None else None
        return {"format": "frame-file", "entries": [{"key": name or fid, "stamp": int(fid) if fid and _is_stamp(fid) else None,
                                                     "name": name if name and parse_frame_name(name) else None, "boxes": inp["cuboids"]}],
                "meta": inp.get("config") or {}, "axes": inp.get("axes")}
    frames = inp["frames"] if isinstance(inp.get("frames"), dict) else inp
    entries, n_names, n_stamps = [], 0, 0
    for k, v in frames.items():
        if not isinstance(v, list):
            continue
        if _is_stamp(k):
            n_stamps += 1
            entries.append({"key": k, "stamp": int(k), "name": None, "boxes": v})
        elif parse_frame_name(k):
            n_names += 1
            entries.append({"key": k, "stamp": None, "name": k, "boxes": v})
    if n_names and not n_stamps:
        fmt = "frame-names-bare" if frames is inp else "frame-names"
    elif n_stamps and not n_names:
        fmt = "stamps"
    else:
        fmt = "mixed" if n_names else "empty"
    return {"format": fmt, "entries": entries, "meta": inp.get("meta") or {}, "axes": inp.get("axes") if isinstance(inp.get("axes"), str) else None}


def _axes(a):
    if a == "vehicle":
        return {"name": "vehicle", "yaw": 0.0}
    return resolve_axes(a)


def load_detections_3d(inp, axes=None, stamps=None, sequence=None, min_score: float = 0.0, default_score: float = 1.0):
    """Load 3D detections (see the module docstring for the layouts).

    Args:
        inp: Path to a file or folder, JSON text, a dict, or ``{relative path: text}`` of per-frame files.
        axes: Frame of the boxes in the file: ``"once"`` (default), ``"kitti"``, ``"vehicle"`` or ``{"yaw"}``.
            A generic file may name it in ``"axes"``; an explicit argument wins.
        stamps: Time-sorted LiDAR stamps (ms) to turn ``sNNfII`` names into stamps: a list (for ``sequence`` or the only
            sequence in the file) or ``{seq number or "sequence_NN": list}``.
        sequence: Keep only frame names of this sequence.
        min_score: Drop boxes below this score. default_score: Score for boxes without one.

    Returns:
        ``{"format", "by_stamp": {ms str: [box]}, "by_name": {name: [box]}, "unresolved", "sequences", "count",
        "unknown_class", "meta", "axes"}`` with vehicle-frame boxes ``{x, y, z, len, wid, hgt, yaw, cls, name, score, src}``.
    """
    c = _collect3d(inp)
    ax = _axes(axes if axes is not None else (c["axes"] or "once"))
    seq_want = sequence_number(sequence)
    seqs = sorted({parse_frame_name(e["name"])["seq"] for e in c["entries"] if e["name"]})

    def stamps_for(seq):
        if stamps is None:
            return None
        if isinstance(stamps, (list, tuple)):
            if seq_want is not None:
                return stamps if seq == seq_want else None
            return stamps if len(seqs) <= 1 else None
        return stamps.get(seq) or stamps.get(str(seq)) or stamps.get(f"sequence_{seq:02d}")

    by_stamp, by_name, unresolved = {}, {}, []
    count = unknown = 0
    for e in c["entries"]:
        stamp = e["stamp"]
        if e["name"]:
            fn = parse_frame_name(e["name"])
            if seq_want is not None and fn["seq"] != seq_want:
                continue
            if stamp is None:
                st = stamps_for(fn["seq"])
                if st is not None and fn["index"] < len(st):
                    stamp = int(st[fn["index"]])
        boxes = []
        for r in e["boxes"]:
            b = _norm_box3d(r, ax, default_score)
            if b is None or b["score"] < min_score:
                continue
            if not b["cls"]:
                unknown += 1
            boxes.append(b)
        count += len(boxes)
        if e["name"]:
            by_name[e["name"]] = boxes
        if stamp is not None:
            by_stamp.setdefault(str(stamp), []).extend(boxes)
        elif e["name"]:
            unresolved.append(e["name"])
    return {"format": c["format"], "by_stamp": by_stamp, "by_name": by_name, "unresolved": unresolved, "sequences": seqs,
            "count": count, "unknown_class": unknown, "meta": c["meta"], "axes": ax["name"]}


def align_to_stamps(dets, stamps):
    """One entry per stamp: the boxes, or None when the file has no entry for that frame."""
    return [dets["by_stamp"].get(str(s)) for s in stamps]


def format_detections_3d(by_stamp, axes="once", meta=None) -> str:
    """Vehicle-frame boxes per stamp -> generic per-timestamp JSON text."""
    ax = _axes(axes)
    r = lambda v: round(float(v) * 1e4) / 1e4  # noqa: E731
    frames = {}
    for k in sorted(by_stamp):
        out = []
        for b in by_stamp[k]:
            s = box_to_sensor({"x": b["x"], "y": b["y"], "z": b["z"], "len": b["len"], "wid": b["wid"], "hgt": b["hgt"], "yaw": b["yaw"]}, ax)
            out.append({"x": r(s["x"]), "y": r(s["y"]), "z": r(s["z"]), "length": r(b["len"]), "width": r(b["wid"]), "height": r(b["hgt"]),
                        "yaw": r(s["yaw"]), "label": CLASS_NAMES.get(b["cls"], b.get("name", "unknown")), "score": r(b.get("score", 1.0))})
        frames[k] = out
    return json.dumps({"version": 1, "axes": ax["name"], "meta": meta or {}, "frames": frames})


# ------------------------------------------------------------------ 2D

def rect_inter(a, b) -> float:
    w = min(a[2], b[2]) - max(a[0], b[0])
    h = min(a[3], b[3]) - max(a[1], b[1])
    return w * h if w > 0 and h > 0 else 0.0


def rect_area(a) -> float:
    return max(0.0, a[2] - a[0]) * max(0.0, a[3] - a[1])


def rect_iou(a, b) -> float:
    i = rect_inter(a, b)
    u = rect_area(a) + rect_area(b) - i
    return i / u if u > 0 else 0.0


def merge_riders(dets, min_overlap: float = 0.3):
    """Merge each person riding a bicycle/motorcycle into one Cyclist box. Returns ``(dets, merged)``."""
    cycles = [i for i, d in enumerate(dets) if d["cls"] == 4 and d.get("coco")]
    persons = [i for i, d in enumerate(dets) if d["cls"] == 5]
    used = set()
    out = [dict(d) for d in dets]
    merged = 0
    for ci in cycles:
        c = dets[ci]["xyxy"]
        zone = [c[0], c[1] - (c[3] - c[1]), c[2], c[3]]
        best, best_r = -1, min_overlap
        for pi in persons:
            if pi in used:
                continue
            p = dets[pi]["xyxy"]
            r = rect_inter(p, zone) / max(1e-9, rect_area(p))
            cx = (p[0] + p[2]) / 2
            if r >= best_r and c[0] <= cx <= c[2]:
                best, best_r = pi, r
        if best < 0:
            continue
        used.add(best)
        p = dets[best]["xyxy"]
        out[ci]["xyxy"] = [min(c[0], p[0]), min(c[1], p[1]), max(c[2], p[2]), max(c[3], p[3])]
        out[ci]["score"] = max(dets[ci]["score"], dets[best]["score"])
        out[ci]["rider"] = True
        merged += 1
    return [d for i, d in enumerate(out) if i not in used], merged


def load_detections_2d(inp, min_score: float = 0.0, merge_riders_: bool = True):
    """Load 2D detections ``{"version": 1, "frames": {ms: {cam: [{xyxy, cls, score}]}}}``.

    Returns:
        ``{"by_stamp": {ms str: {cam: [{xyxy, cls, name, score}]}}, "cameras", "count", "ignored", "riders", "version"}``.
    """
    j = _read_input(inp) if not isinstance(inp, dict) else inp
    if not isinstance(j, dict) or "frames" not in j:
        raise ValueError('2D detections: expected {"version": 1, "frames": {...}}')
    by_stamp, cams = {}, set()
    count = ignored = riders = 0
    for k, per_cam in j["frames"].items():
        if not isinstance(per_cam, dict):
            continue
        frame = {}
        for cam, lst in per_cam.items():
            if not isinstance(lst, list):
                continue
            cams.add(cam)
            dets = []
            for r in lst:
                xyxy = r.get("xyxy") or r.get("box") or r.get("bbox_xyxy")
                if not xyxy and r.get("xywh"):
                    q = r["xywh"]
                    xyxy = [q[0], q[1], q[0] + q[2], q[1] + q[3]]
                if not isinstance(xyxy, (list, tuple)) or len(xyxy) < 4 or not all(math.isfinite(_num(v)) for v in xyxy[:4]):
                    ignored += 1
                    continue
                raw = _pick(r, ["cls", "label", "class", "name"])
                cls = class_id(raw)
                sc = _num(r.get("score"))
                if not math.isfinite(sc):
                    sc = _num(r.get("conf"))
                score = sc if math.isfinite(sc) else 1.0
                if not cls:
                    ignored += 1
                    continue
                if score < min_score:
                    continue
                b = [float(v) for v in xyxy[:4]]
                d = {"xyxy": [min(b[0], b[2]), min(b[1], b[3]), max(b[0], b[2]), max(b[1], b[3])], "cls": cls, "name": CLASS_NAMES[cls], "score": score}
                low = raw.lower() if isinstance(raw, str) else ""
                if low in ("bicycle", "motorcycle", "motorbike"):
                    d["coco"] = low
                dets.append(d)
            if merge_riders_:
                dets, m = merge_riders(dets)
                riders += m
            for d in dets:
                d.pop("coco", None)
            count += len(dets)
            frame[cam] = dets
        by_stamp[str(k)] = frame
    return {"by_stamp": by_stamp, "cameras": sorted(cams), "count": count, "ignored": ignored, "riders": riders, "version": j.get("version", 1)}


def format_detections_2d(by_stamp) -> str:
    """2D detections per stamp per camera -> JSON text in the documented format."""
    frames = {}
    for k in sorted(by_stamp):
        frames[k] = {}
        for cam in sorted(by_stamp[k]):
            frames[k][cam] = [{"xyxy": [round(float(v) * 10) / 10 for v in d["xyxy"]],
                               "cls": CLASS_NAMES.get(d["cls"], "unknown").lower() if isinstance(d["cls"], int) else d["cls"],
                               "score": round(float(d.get("score", 1.0)) * 1e4) / 1e4} for d in by_stamp[k][cam]]
    return json.dumps({"version": 1, "frames": frames})


def image_rect(cam, b, steps: int = 8, min_area: float = 16):
    """Image rectangle enclosing the (distorted) projection of a vehicle-frame box, clipped to the image, or None."""
    lines = project_box(cam, b, steps=steps)
    if not lines:
        return None
    x1 = min(float(l[:, 0].min()) for l in lines)
    x2 = max(float(l[:, 0].max()) for l in lines)
    y1 = min(float(l[:, 1].min()) for l in lines)
    y2 = max(float(l[:, 1].max()) for l in lines)
    if not (x2 > x1 and y2 > y1):
        return None
    c = [max(0.0, x1), max(0.0, y1), min(float(cam["width"]), x2), min(float(cam["height"]), y2)]
    area = rect_area(c)
    if area < min_area:
        return None
    return {"xyxy": c, "area": area, "truncated": c != [x1, y1, x2, y2]}


# ---------------------------------------------------------- simulated detectors

def _wrap_pi(a):
    a = math.fmod(a + math.pi, 2 * math.pi)
    if a < 0:
        a += 2 * math.pi
    return a - math.pi


SIM3D_DEFAULTS = {
    "seed": 1, "pos_noise": 0.15, "size_noise": 0.05, "yaw_noise": 0.05, "flip_rate": 0.27,
    "miss_rate": {1: 0.1, 2: 0.15, 3: 0.15, 4: 0.4, 5: 0.5}, "confuse": {2: 1, 3: 1}, "confuse_rate": 0.5,
    "score_tp": (0.45, 0.95), "fp_per_frame": 3, "fp_range": 40, "score_fp": (0.3, 0.6), "max_range": math.inf,
}


def simulate_detections_3d(labels, **opts):
    """Imperfect 3D detections from labels (same numbers as ``simulateDetections3d`` in JavaScript)."""
    o = dict(SIM3D_DEFAULTS)
    o.update(opts)
    o["miss_rate"] = dict(SIM3D_DEFAULTS["miss_rate"], **{int(k): v for k, v in (opts.get("miss_rate") or {}).items()})
    out_all = []
    for k, frame in enumerate(labels):
        rng = JsRng(f"{o['seed']}/det3d/{k}")
        out = []
        for gi, g in enumerate(frame):
            u_miss = rng.next()
            n = [rng.gauss(0, 1) for _ in range(7)]
            u_flip, u_conf, u_score = rng.next(), rng.next(), rng.next()
            if u_miss < o["miss_rate"].get(g["cls"], 0) or math.hypot(g["x"], g["y"]) > o["max_range"]:
                continue
            yaw = g["yaw"] + o["yaw_noise"] * n[6]
            if u_flip < o["flip_rate"]:
                yaw += math.pi
            cls = o["confuse"][g["cls"]] if g["cls"] in o["confuse"] and u_conf < o["confuse_rate"] else g["cls"]
            out.append({"x": g["x"] + o["pos_noise"] * n[0], "y": g["y"] + o["pos_noise"] * n[1], "z": g["z"] + o["pos_noise"] * 0.5 * n[2],
                        "len": g["len"] * (1 + o["size_noise"] * n[3]), "wid": g["wid"] * (1 + o["size_noise"] * n[4]),
                        "hgt": g["hgt"] * (1 + o["size_noise"] * n[5]), "yaw": _wrap_pi(yaw), "cls": cls, "name": CLASS_NAMES[cls],
                        "score": o["score_tp"][0] + (o["score_tp"][1] - o["score_tp"][0]) * u_score, "src": "3d", "truth_index": gi})
        z_ref = frame[0]["z"] - frame[0]["hgt"] / 2 if frame else -1.8
        for _ in range(int(o["fp_per_frame"])):
            u = [rng.next() for _ in range(5)]
            r = 5 + (o["fp_range"] - 5) * math.sqrt(u[0])
            a = 2 * math.pi * u[1]
            cls = 1 if u[2] < 0.6 else 5 if u[2] < 0.8 else 4
            ln, wd, hg = (4.2, 1.8, 1.5) if cls == 1 else (0.6, 0.6, 1.7) if cls == 5 else (1.8, 0.6, 1.7)
            out.append({"x": r * math.cos(a), "y": r * math.sin(a), "z": z_ref + hg / 2, "len": ln, "wid": wd, "hgt": hg,
                        "yaw": _wrap_pi(2 * math.pi * u[3]), "cls": cls, "name": CLASS_NAMES[cls],
                        "score": o["score_fp"][0] + (o["score_fp"][1] - o["score_fp"][0]) * u[4], "src": "3d", "truth_index": -1})
        out_all.append(out)
    return out_all


SIM2D_DEFAULTS = {"seed": 1, "miss_rate": 0.1, "jitter": 0.04, "score_tp": (0.55, 0.95), "fp_per_image": 0.5, "score_fp": (0.3, 0.7), "min_height": 12}


def simulate_detections_2d(labels, cameras, **opts):
    """Imperfect 2D detections from labels projected into every camera (twin of ``simulateDetections2d``)."""
    o = dict(SIM2D_DEFAULTS)
    o.update(opts)
    out_all = []
    for k, frame in enumerate(labels):
        out = {}
        for name in sorted(cameras):
            cam = cameras[name]
            rng = JsRng(f"{o['seed']}/det2d/{k}/{name}")
            lst = []
            for gi, g in enumerate(frame):
                r = image_rect(cam, g)
                if r is None:
                    continue
                u_miss = rng.next()
                n = [rng.gauss(0, 1) for _ in range(4)]
                u_score = rng.next()
                x1, y1, x2, y2 = r["xyxy"]
                w, h = x2 - x1, y2 - y1
                if u_miss < o["miss_rate"] or h < o["min_height"]:
                    continue
                q = [x1 + o["jitter"] * w * n[0], y1 + o["jitter"] * h * n[1], x2 + o["jitter"] * w * n[2], y2 + o["jitter"] * h * n[3]]
                c = [max(0.0, min(q[0], q[2])), max(0.0, min(q[1], q[3])), min(float(cam["width"]), max(q[0], q[2])), min(float(cam["height"]), max(q[1], q[3]))]
                lst.append({"xyxy": c, "cls": g["cls"], "name": CLASS_NAMES[g["cls"]],
                            "score": o["score_tp"][0] + (o["score_tp"][1] - o["score_tp"][0]) * u_score, "truth_index": gi})
            u = [rng.next() for _ in range(6)]
            if u[0] < o["fp_per_image"]:
                w, h = 40 + 160 * u[3], 40 + 160 * u[4]
                x1, y1 = u[1] * (cam["width"] - w), u[2] * (cam["height"] - h)
                lst.append({"xyxy": [x1, y1, x1 + w, y1 + h], "cls": 1, "name": CLASS_NAMES[1],
                            "score": o["score_fp"][0] + (o["score_fp"][1] - o["score_fp"][0]) * u[5], "truth_index": -1})
            out[name] = lst
        out_all.append(out)
    return out_all
