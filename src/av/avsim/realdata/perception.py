"""Clustering, L-shape boxes, BEV IoU and the detection pipeline
(mirrors ``src/perception/cluster.js``, ``boxes.js`` and ``pipeline.js``)."""
from __future__ import annotations

import math
import time

import numpy as np

from .ground import ransac_ground, plane_z
from .hungarian import hungarian
from .nn import Grid2D

__all__ = ["cluster_grid", "dbscan", "fit_lshape", "bev_corners", "iou_bev", "points_in_box", "run_pipeline",
           "evaluate_detections", "visible_labels", "PIPELINE_DEFAULTS"]

PIPELINE_DEFAULTS = {
    "max_range": 50.0, "ego_len": 5.0, "ego_wid": 2.4,
    "ground": {"iters": 100, "dist": 0.15, "seed": 1, "max_range": 30},
    "h_min": 0.25, "h_max": 3.5,
    "cluster": "grid", "grid": {"cell": 0.3, "reach": 1, "min_pts": 8}, "dbscan": {"eps": 0.5, "min_pts": 4, "min_cluster": 8},
    "lshape": {"criterion": "closeness"},
    "box": {"min_len": 0.3, "max_len": 12.0, "max_wid": 3.2, "min_hgt": 0.8, "max_hgt": 3.8, "max_area": 36.0},
}


def _finalize(label, min_pts):
    """Renumber clusters by first appearance and drop small ones (in place)."""
    lab = label
    valid = lab >= 0
    if not valid.any():
        return {"label": lab, "members": [], "n": 0}
    ids, first, counts = np.unique(lab[valid], return_index=True, return_counts=True)
    pos = np.nonzero(valid)[0]
    order = np.argsort(pos[first], kind="stable")
    remap = {}
    k = 0
    for oi in order:
        if counts[oi] >= min_pts:
            remap[int(ids[oi])] = k
            k += 1
    lut = np.full(int(ids.max()) + 1, -1, np.int64)
    for a, b in remap.items():
        lut[a] = b
    new = np.where(valid, lut[np.where(valid, lab, 0)], -1)
    members = [np.nonzero(new == c)[0].astype(np.int32) for c in range(k)]
    return {"label": new.astype(np.int32), "members": members, "n": k}


def cluster_grid(xyz, mask, cell=0.3, reach=1, min_pts=5):
    """Connected components of occupied BEV cells (8-neighbourhood dilated by ``reach``)."""
    p = np.asarray(xyz, np.float32).reshape(-1, 3).astype(np.float64)
    n = len(p)
    m = np.asarray(mask, bool)
    inv = 1.0 / cell
    ix = np.floor(p[:, 0] * inv).astype(np.int64)
    iy = np.floor(p[:, 1] * inv).astype(np.int64)
    key = (ix + 32768) * 65536 + (iy + 32768)
    sel = np.nonzero(m)[0]
    label = np.full(n, -1, np.int64)
    if not len(sel):
        return _finalize(label, min_pts)
    ukeys, inv_idx = np.unique(key[sel], return_inverse=True)
    ncell = len(ukeys)
    cx = ukeys // 65536 - 32768
    cy = ukeys % 65536 - 32768
    parent = np.arange(ncell)

    def find(a):
        while parent[a] != a:
            parent[a] = parent[parent[a]]
            a = parent[a]
        return a

    for dx in range(-reach, reach + 1):
        for dy in range(-reach, reach + 1):
            if not dx and not dy:
                continue
            nk = (cx + dx + 32768) * 65536 + (cy + dy + 32768)
            pos = np.minimum(np.searchsorted(ukeys, nk), ncell - 1)
            hit = np.nonzero(ukeys[pos] == nk)[0]
            for c, o in zip(hit, pos[hit]):
                ra, rb = find(c), find(o)
                if ra != rb:
                    if ra < rb:
                        parent[rb] = ra
                    else:
                        parent[ra] = rb
    roots = np.array([find(c) for c in range(ncell)])
    label[sel] = roots[inv_idx]
    return _finalize(label, min_pts)


def dbscan(xyz, mask, eps=0.5, min_pts=4, min_cluster=5):
    """BEV DBSCAN (points visited in index order)."""
    p = np.asarray(xyz, np.float32).reshape(-1, 3).astype(np.float64)
    idx = np.nonzero(np.asarray(mask, bool))[0]
    m = len(idx)
    label = np.full(len(p), -1, np.int64)
    if not m:
        return _finalize(label, min_cluster)
    g = Grid2D(p[idx, 0], p[idx, 1], cell=eps)
    nb_idx, nb_ok = g.radius_padded(eps)
    nbs = [nb_idx[i][nb_ok[i]] for i in range(m)]
    lab = np.full(m, -2, np.int64)
    cid = 0
    for k in range(m):
        if lab[k] != -2:
            continue
        if len(nbs[k]) < min_pts:
            lab[k] = -1
            continue
        lab[k] = cid
        queue = []
        for j in nbs[k]:
            if lab[j] == -2:
                queue.append(j)
                lab[j] = cid
            elif lab[j] == -1:
                lab[j] = cid
        qh = 0
        while qh < len(queue):
            j = queue[qh]
            qh += 1
            if len(nbs[j]) < min_pts:
                continue
            for q in nbs[j]:
                if lab[q] == -2:
                    queue.append(q)
                    lab[q] = cid
                elif lab[q] == -1:
                    lab[q] = cid
        cid += 1
    label[idx] = np.where(lab >= 0, lab, -1)
    return _finalize(label, min_cluster)


def fit_lshape(xs, ys, step=math.pi / 180, criterion="closeness", d0=0.01):
    """Search-based L-shape rectangle fit; returns ``{x, y, len, wid, yaw, score}`` (yaw in (-pi/2, pi/2])."""
    xs = np.asarray(xs, float)
    ys = np.asarray(ys, float)
    n_steps = int(_js_round((math.pi / 2) / step))
    th = np.arange(n_steps) * step
    c, s = np.cos(th)[:, None], np.sin(th)[:, None]
    c1 = c * xs[None, :] + s * ys[None, :]
    c2 = -s * xs[None, :] + c * ys[None, :]
    mn1, mx1 = c1.min(1, keepdims=True), c1.max(1, keepdims=True)
    mn2, mx2 = c2.min(1, keepdims=True), c2.max(1, keepdims=True)
    if criterion == "area":
        score = -((mx1 - mn1) * (mx2 - mn2))[:, 0]
    else:
        d1 = np.minimum(mx1 - c1, c1 - mn1)
        d2 = np.minimum(mx2 - c2, c2 - mn2)
        score = np.cumsum(1.0 / np.maximum(np.minimum(d1, d2), d0), axis=1)[:, -1]  # sequential sum
    k = int(np.argmax(score))  # first maximum, like the strict '>' in JavaScript
    best_th = float(th[k])
    cb, sb = math.cos(best_th), math.sin(best_th)
    a = cb * xs + sb * ys
    b = -sb * xs + cb * ys
    m1, m2 = (a.min() + a.max()) / 2, (b.min() + b.max()) / 2
    e1, e2 = a.max() - a.min(), b.max() - b.min()
    x, y = cb * m1 - sb * m2, sb * m1 + cb * m2
    ln, wd, yaw = e1, e2, best_th
    if e2 > e1:
        ln, wd, yaw = e2, e1, best_th + math.pi / 2
    if yaw > math.pi / 2:
        yaw -= math.pi
    return {"x": float(x), "y": float(y), "len": float(ln), "wid": float(wd), "yaw": float(yaw), "score": float(score[k])}


def _js_round(x):
    return math.floor(x + 0.5)


def bev_corners(b):
    """Counter-clockwise BEV corners of a box dict."""
    c, s, hl, hw = math.cos(b["yaw"]), math.sin(b["yaw"]), b["len"] / 2, b["wid"] / 2
    return [(b["x"] + c * u - s * v, b["y"] + s * u + c * v) for u, v in ((hl, hw), (-hl, hw), (-hl, -hw), (hl, -hw))]


def _clip(subject, clip):
    out = subject
    for i in range(len(clip)):
        if not out:
            break
        a, b = clip[i], clip[(i + 1) % len(clip)]

        def inside(p):
            return (b[0] - a[0]) * (p[1] - a[1]) - (b[1] - a[1]) * (p[0] - a[0]) >= 0

        def inter(p, q):
            x1, y1, x2, y2 = p[0], p[1], q[0], q[1]
            dx, dy = b[0] - a[0], b[1] - a[1]
            den = (x2 - x1) * dy - (y2 - y1) * dx
            t = 0 if den == 0 else ((a[0] - x1) * dy - (a[1] - y1) * dx) / den
            return (x1 + t * (x2 - x1), y1 + t * (y2 - y1))

        inp, out = out, []
        for k in range(len(inp)):
            p, q = inp[k], inp[(k + 1) % len(inp)]
            ip, iq = inside(p), inside(q)
            if ip:
                out.append(p)
                if not iq:
                    out.append(inter(p, q))
            elif iq:
                out.append(inter(p, q))
    return out


def iou_bev(a, b) -> float:
    """IoU of two rotated rectangles (dicts with x, y, len, wid, yaw)."""
    r = (max(a["len"], a["wid"]) + max(b["len"], b["wid"])) / 2 * 1.5
    if abs(a["x"] - b["x"]) > r or abs(a["y"] - b["y"]) > r:
        return 0.0
    poly = _clip(bev_corners(a), bev_corners(b))
    ai = 0.0
    if len(poly) >= 3:
        ai = abs(sum(poly[i][0] * poly[(i + 1) % len(poly)][1] - poly[(i + 1) % len(poly)][0] * poly[i][1] for i in range(len(poly))) / 2)
    u = a["len"] * a["wid"] + b["len"] * b["wid"] - ai
    return ai / u if u > 0 else 0.0


def points_in_box(xyz, b, margin=0.0):
    """Boolean mask of points inside a 3D box (z = centre)."""
    p = np.asarray(xyz, np.float32).reshape(-1, 3).astype(np.float64)
    c, s = math.cos(b["yaw"]), math.sin(b["yaw"])
    dx, dy, dz = p[:, 0] - b["x"], p[:, 1] - b["y"], p[:, 2] - b["z"]
    u, v = c * dx + s * dy, -s * dx + c * dy
    return (np.abs(u) <= b["len"] / 2 + margin) & (np.abs(v) <= b["wid"] / 2 + margin) & (np.abs(dz) <= b["hgt"] / 2 + margin)


def _merge(base, over):
    out = dict(base)
    for k, v in (over or {}).items():
        out[k] = dict(base[k], **v) if isinstance(v, dict) and isinstance(base.get(k), dict) else v
    return out


def run_pipeline(xyz, **opts):
    """crop -> RANSAC ground -> clustering -> L-shape -> filter. Returns detections, stages (name, count, ms) and masks."""
    o = _merge(PIPELINE_DEFAULTS, opts)
    p32 = np.asarray(xyz, np.float32).reshape(-1, 3)
    p = p32.astype(np.float64)
    n = len(p)
    stages = []
    t = [time.perf_counter()]
    t_start = t[0]

    def lap(name, count):
        t1 = time.perf_counter()
        stages.append({"name": name, "count": int(count), "ms": (t1 - t[0]) * 1000})
        t[0] = t1

    lap("input", n)
    kept = (p[:, 0] ** 2 + p[:, 1] ** 2 <= o["max_range"] ** 2) & ~((np.abs(p[:, 0]) < o["ego_len"] / 2) & (np.abs(p[:, 1]) < o["ego_wid"] / 2))
    lap("crop", kept.sum())
    g = ransac_ground(p32, **o["ground"])
    h = g["height"]
    ground = kept & (h < o["h_min"])
    obj = kept & (h >= o["h_min"]) & (h <= o["h_max"])
    lap("ground", obj.sum())
    cl = dbscan(p32, obj, **o["dbscan"]) if o["cluster"] == "dbscan" else cluster_grid(p32, obj, **o["grid"])
    lap("cluster", cl["n"])
    raw = []
    for k, idx in enumerate(cl["members"]):
        r = fit_lshape(p[idx, 0], p[idx, 1], **o["lshape"])
        zg = plane_z(g, r["x"], r["y"])
        hgt = max(0.1, float(p32[idx, 2].max()) - zg)
        raw.append({"x": r["x"], "y": r["y"], "z": zg + hgt / 2, "len": max(r["len"], 0.1), "wid": max(r["wid"], 0.1), "hgt": hgt,
                    "yaw": r["yaw"], "points": int(len(idx)), "cluster": k})
    lap("boxes", len(raw))
    bo = o["box"]
    dets = [d for d in raw if bo["min_len"] <= d["len"] <= bo["max_len"] and d["wid"] <= bo["max_wid"]
            and bo["min_hgt"] <= d["hgt"] <= bo["max_hgt"] and d["len"] * d["wid"] <= bo["max_area"]]
    lap("filter", len(dets))
    return {"detections": dets, "ground": {"normal": g["normal"], "d": g["d"]}, "stages": stages,
            "masks": {"kept": kept, "ground": ground, "object": obj}, "label": cl["label"], "height": h,
            "total_ms": (time.perf_counter() - t_start) * 1000}


def evaluate_detections(dets, gts, max_dist=2.0, min_iou=0.0, max_range=math.inf):
    """Hungarian matching on BEV centre distance; precision, recall, mean IoU and TP/FP/FN index lists."""
    D = [i for i, d in enumerate(dets) if math.hypot(d["x"], d["y"]) <= max_range]
    G = [j for j, g in enumerate(gts) if math.hypot(g["x"], g["y"]) <= max_range]
    cost = []
    for i in D:
        row = []
        for j in G:
            d = math.hypot(dets[i]["x"] - gts[j]["x"], dets[i]["y"] - gts[j]["y"])
            if d > max_dist or (min_iou > 0 and iou_bev(dets[i], gts[j]) < min_iou):
                row.append(math.inf)
            else:
                row.append(d)
        cost.append(row)
    pairs = hungarian(cost)["pairs"] if D and G else []
    tp = [{"det": D[r], "gt": G[c], "iou": iou_bev(dets[D[r]], gts[G[c]]), "dist": cost[r][c]} for r, c in pairs]
    ud, ug = {m["det"] for m in tp}, {m["gt"] for m in tp}
    fp = [i for i in D if i not in ud]
    fn = [j for j in G if j not in ug]
    prec = len(tp) / (len(tp) + len(fp)) if (tp or fp) else 0.0
    rec = len(tp) / (len(tp) + len(fn)) if (tp or fn) else 0.0
    miou = sum(m["iou"] for m in tp) / len(tp) if tp else 0.0
    return {"tp": tp, "fp": fp, "fn": fn, "precision": prec, "recall": rec, "mean_iou": miou}


def visible_labels(xyz, labels, min_points=5):
    """Labels with at least ``min_points`` LiDAR points inside; returns ``(visible, counts)``."""
    counts = [int(points_in_box(xyz, b).sum()) for b in labels]
    return [b for b, c in zip(labels, counts) if c >= min_points], counts
