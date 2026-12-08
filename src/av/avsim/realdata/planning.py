"""BEV occupancy grid and planners (mirrors ``src/planning/*.js``).

Grid cell ``(i, j)`` covers ``x in [x0 + i res, x0 + (i+1) res)``, ``y in [y0 + j res, ...)``;
arrays are indexed ``[j, i]`` (row = y).
"""
from __future__ import annotations

import heapq
import math
import time

import numpy as np

from ..vehicle import CAR, step_bicycle
from .once import wrap_pi
from .perception import points_in_box

__all__ = ["Grid", "footprint", "body_clearance", "min_clearance", "dijkstra_field", "arc", "hybrid_astar",
           "smooth_path", "follow_path", "pure_pursuit", "reference_line", "frenet_plan"]


def _edt1d(f):
    n = len(f)
    v = np.zeros(n, np.int64)
    z = np.zeros(n + 1)
    d = np.zeros(n)
    k = 0
    v[0], z[0], z[1] = 0, -np.inf, np.inf
    for q in range(1, n):
        while True:
            p = v[k]
            s = ((f[q] + q * q) - (f[p] + p * p)) / (2 * q - 2 * p)
            if s <= z[k] and k > 0:
                k -= 1
            else:
                break
        k += 1
        v[k], z[k], z[k + 1] = q, s, np.inf
    k = 0
    for q in range(n):
        while z[k + 1] < q:
            k += 1
        p = v[k]
        d[q] = (q - p) * (q - p) + f[p]
    return d


class Grid:
    """Occupancy grid with an exact Euclidean distance field.

    Args:
        x0, y0: Lower-left corner (m).
        width, height: Extent (m).
        res: Cell size (m).
    """

    def __init__(self, x0: float, y0: float, width: float, height: float, res: float = 0.2):
        self.x0, self.y0, self.res = float(x0), float(y0), float(res)
        self.nx = max(1, int(math.ceil(width / res)))
        self.ny = max(1, int(math.ceil(height / res)))
        self.hits = np.zeros((self.ny, self.nx), np.uint16)
        self.occ = np.zeros((self.ny, self.nx), np.uint8)
        self.dist = None

    def cell(self, x, y):
        """``(i, j, inside)`` arrays for points."""
        i = np.floor((np.asarray(x, float) - self.x0) / self.res).astype(np.int64)
        j = np.floor((np.asarray(y, float) - self.y0) / self.res).astype(np.int64)
        return i, j, (i >= 0) & (j >= 0) & (i < self.nx) & (j < self.ny)

    def add_points(self, xyz, pose=None, heights=None, h_min=0.3, h_max=2.5, z_min=-1.3, z_max=1.0, exclude=None, max_range=60.0,
                   ego=(5.0, 2.4)):
        """Add obstacle points (vehicle frame) placed with ``pose`` (dict x, y, yaw); the ego footprint ``(len, wid)``
        around the sensor is skipped (None keeps it). Returns the count added."""
        p = np.asarray(xyz, np.float32).reshape(-1, 3).astype(np.float64)
        keep = p[:, 0] ** 2 + p[:, 1] ** 2 <= max_range ** 2
        if ego is not None:
            keep &= ~((np.abs(p[:, 0]) < ego[0] / 2) & (np.abs(p[:, 1]) < ego[1] / 2))
        if heights is not None:
            h = np.asarray(heights)
            keep &= (h >= h_min) & (h <= h_max)
        else:
            keep &= (p[:, 2] >= z_min) & (p[:, 2] <= z_max)
        if exclude:
            for b in exclude:
                keep &= ~points_in_box(p, b, margin=0.3)
        q = p[keep]
        if pose is not None:
            c, s = math.cos(pose["yaw"]), math.sin(pose["yaw"])
            wx, wy = pose["x"] + c * q[:, 0] - s * q[:, 1], pose["y"] + s * q[:, 0] + c * q[:, 1]
        else:
            wx, wy = q[:, 0], q[:, 1]
        i, j, ok = self.cell(wx, wy)
        seen = np.zeros(self.nx * self.ny, np.int64)
        seen[j[ok] * self.nx + i[ok]] = 1  # one hit per scan and cell
        self.hits = np.minimum(self.hits.astype(np.int64) + seen.reshape(self.ny, self.nx), 65535).astype(np.uint16)
        self.dist = None
        return int(ok.sum())

    def threshold(self, min_hits: int = 2) -> int:
        """Cells seen in >= ``min_hits`` scans become static obstacles (1); dynamic cells (2) are kept."""
        dyn = self.occ == 2
        self.occ = np.where(dyn, 2, (self.hits >= min_hits).astype(np.uint8)).astype(np.uint8)
        self.dist = None
        return int((self.occ == 1).sum())

    def add_boxes(self, boxes, pad: float = 0.0, value: int = 2) -> int:
        """Rasterise boxes (dicts x, y, len, wid, yaw) as obstacles."""
        n = 0
        for b in boxes:
            c, s = math.cos(b["yaw"]), math.sin(b["yaw"])
            hl, hw = b["len"] / 2 + pad, b["wid"] / 2 + pad
            r = math.hypot(hl, hw)
            i0, i1 = max(0, int(math.floor((b["x"] - r - self.x0) / self.res))), min(self.nx - 1, int(math.floor((b["x"] + r - self.x0) / self.res)))
            j0, j1 = max(0, int(math.floor((b["y"] - r - self.y0) / self.res))), min(self.ny - 1, int(math.floor((b["y"] + r - self.y0) / self.res)))
            if i1 < i0 or j1 < j0:
                continue
            ii, jj = np.meshgrid(np.arange(i0, i1 + 1), np.arange(j0, j1 + 1))
            dx = self.x0 + (ii + 0.5) * self.res - b["x"]
            dy = self.y0 + (jj + 0.5) * self.res - b["y"]
            inside = (np.abs(c * dx + s * dy) <= hl) & (np.abs(-s * dx + c * dy) <= hw)
            self.occ[jj[inside], ii[inside]] = value
            n += int(inside.sum())
        self.dist = None
        return n

    def compute_distance(self) -> np.ndarray:
        """Exact distance (m) from each cell centre to the nearest occupied cell centre."""
        INF = 1e20
        f = np.where(self.occ > 0, 0.0, INF)
        tmp = np.empty_like(f)
        for i in range(self.nx):
            tmp[:, i] = _edt1d(f[:, i])
        out = np.empty_like(f)
        for j in range(self.ny):
            out[j, :] = _edt1d(tmp[j, :])
        self.dist = (np.sqrt(out) * self.res).astype(np.float32)
        return self.dist

    def clearance(self, x, y):
        """Distance field at points (0 outside the grid)."""
        if self.dist is None:
            self.compute_distance()
        i, j, ok = self.cell(x, y)
        out = np.zeros(np.shape(i), np.float64)
        out[ok] = self.dist[j[ok], i[ok]]
        return out


def footprint(length=4.6, width=1.9, n=3):
    """Circle cover of the car: ``(offsets, radius)``."""
    seg = length / n
    return [-length / 2 + seg * (k + 0.5) for k in range(n)], math.hypot(seg / 2, width / 2)


def body_clearance(g: Grid, pose, fp=None) -> float:
    """min over footprint circles of (distance - radius) at a pose dict."""
    offs, rad = fp or footprint()
    c, s = math.cos(pose["yaw"]), math.sin(pose["yaw"])
    xs = [pose["x"] + c * o for o in offs]
    ys = [pose["y"] + s * o for o in offs]
    return float(np.min(g.clearance(xs, ys))) - rad


def min_clearance(g: Grid, path, fp=None):
    """Smallest body clearance along a path: ``(value, index)``."""
    best, at = math.inf, -1
    for k, p in enumerate(path):
        c = body_clearance(g, p, fp)
        if c < best:
            best, at = c, k
    return best, at


def dijkstra_field(g: Grid, gx: float, gy: float, radius: float) -> np.ndarray:
    """8-connected obstacle-aware distance from the goal cell (inf where unreachable)."""
    if g.dist is None:
        g.compute_distance()
    D = np.full((g.ny, g.nx), np.inf)
    i0, j0, ok = g.cell(gx, gy)
    if not ok:
        return D
    D[j0, i0] = 0.0
    heap = [(0.0, int(j0), int(i0))]
    r, d2 = g.res, g.res * math.sqrt(2)
    nb = [(1, 0, r), (-1, 0, r), (0, 1, r), (0, -1, r), (1, 1, d2), (1, -1, d2), (-1, 1, d2), (-1, -1, d2)]
    free = g.dist >= radius
    while heap:
        d, j, i = heapq.heappop(heap)
        if d > D[j, i]:
            continue
        for di, dj, c in nb:
            a, b = i + di, j + dj
            if 0 <= a < g.nx and 0 <= b < g.ny and free[b, a]:
                nd = d + c
                if nd < D[b, a]:
                    D[b, a] = nd
                    heapq.heappush(heap, (nd, b, a))
    return D


def arc(p, steer, direction, length, wheelbase, ds):
    """Kinematic arc (yaw' = ds tan(steer) / L) sampled every ``ds``; returns a list of pose dicts."""
    n = max(1, int(math.ceil(length / ds)))
    h = length / n
    k = math.tan(steer) / wheelbase
    x, y, yaw = p["x"], p["y"], p["yaw"]
    out = []
    for _ in range(n):
        dyaw = direction * h * k
        ym = yaw + dyaw / 2
        x += direction * h * math.cos(ym)
        y += direction * h * math.sin(ym)
        yaw = wrap_pi(yaw + dyaw)
        out.append({"x": x, "y": y, "yaw": yaw})
    return out


def hybrid_astar(g: Grid, start, goal, wheelbase=2.8, max_steer=0.5, steer_samples=5, step=1.6, ds=0.4, cell_xy=0.5, yaw_bins=72,
                 reverse=False, reverse_penalty=2.0, switch_penalty=5.0, steer_penalty=0.3, steer_change_penalty=0.5, margin=0.15,
                 pos_tol=1.0, yaw_tol=0.26, max_expand=60000, car=(4.6, 1.9)):
    """Hybrid A* (same expansion, costs and heuristic as JavaScript). Returns ``{found, path, cost, expanded, ms, reason}``."""
    t0 = time.perf_counter()
    if g.dist is None:
        g.compute_distance()
    fp = footprint(car[0], car[1])

    def free(p):
        return body_clearance(g, p, fp) > margin

    def fail(why, expanded=0):
        return {"found": False, "path": [], "cost": math.inf, "expanded": expanded, "ms": (time.perf_counter() - t0) * 1000, "reason": why}

    if not free(start):
        return fail("start in collision")
    if not free(goal):
        return fail("goal in collision")
    H = dijkstra_field(g, goal["x"], goal["y"], car[1] / 2 + margin)

    def heur(p):
        i, j, ok = g.cell(p["x"], p["y"])
        e = math.hypot(goal["x"] - p["x"], goal["y"] - p["y"])
        return max(e, float(H[j, i])) if ok else e

    steers = [0.0] if steer_samples <= 1 else [-max_steer + 2 * max_steer * i / (steer_samples - 1) for i in range(steer_samples)]
    dirs = [1, -1] if reverse else [1]

    def key(p):
        ix = math.floor((p["x"] - g.x0) / cell_xy)
        iy = math.floor((p["y"] - g.y0) / cell_xy)
        ib = int(math.floor((wrap_pi(p["yaw"]) + math.pi) / (2 * math.pi) * yaw_bins)) % yaw_bins
        return (ix, iy, ib)

    nodes = [{"x": start["x"], "y": start["y"], "yaw": start["yaw"], "g": 0.0, "parent": -1, "steer": 0.0, "dir": 1}]
    best = {key(start): 0}
    heap = [(heur(start), 0, 0)]
    counter = 1
    expanded, goal_node = 0, -1
    while heap and expanded < max_expand:
        _, _, ni = heapq.heappop(heap)
        nd = nodes[ni]
        k = key(nd)
        if k in best and nodes[best[k]]["g"] < nd["g"] - 1e-9:
            continue
        expanded += 1
        if math.hypot(nd["x"] - goal["x"], nd["y"] - goal["y"]) <= pos_tol and abs(wrap_pi(nd["yaw"] - goal["yaw"])) <= yaw_tol:
            goal_node = ni
            break
        for d in dirs:
            for st in steers:
                seg = arc(nd, st, d, step, wheelbase, ds)
                if not all(free(p) for p in seg):
                    continue
                end = seg[-1]
                cost = step * (reverse_penalty if d < 0 else 1) + steer_penalty * abs(st) + steer_change_penalty * abs(st - nd["steer"])
                if ni != 0 and d != nd["dir"]:
                    cost += switch_penalty
                gn = nd["g"] + cost
                kk = key(end)
                if kk in best and nodes[best[kk]]["g"] <= gn:
                    continue
                nodes.append({"x": end["x"], "y": end["y"], "yaw": end["yaw"], "g": gn, "parent": ni, "steer": st, "dir": d})
                best[kk] = len(nodes) - 1
                h = heur(end)
                if math.isfinite(h):
                    heapq.heappush(heap, (gn + 1.05 * h, counter, len(nodes) - 1))
                    counter += 1
    if goal_node < 0:
        return fail("expansion limit" if expanded >= max_expand else "no path", expanded)
    chain = []
    i = goal_node
    while i >= 0:
        chain.append(nodes[i])
        i = nodes[i]["parent"]
    chain.reverse()
    path = [{"x": start["x"], "y": start["y"], "yaw": start["yaw"], "dir": chain[1]["dir"] if len(chain) > 1 else 1}]
    for a, b in zip(chain, chain[1:]):
        path += [dict(p, dir=b["dir"]) for p in arc(a, b["steer"], b["dir"], step, wheelbase, ds)]
    return {"found": True, "path": path, "cost": nodes[goal_node]["g"], "expanded": expanded, "ms": (time.perf_counter() - t0) * 1000, "reason": ""}


def _with_headings(pts):
    n = len(pts)
    out = []
    for i, p in enumerate(pts):
        a, b = pts[max(0, i - 1)], pts[min(n - 1, i + 1)]
        yaw = math.atan2(b["y"] - a["y"], b["x"] - a["x"])
        if p.get("dir", 1) < 0:
            yaw = wrap_pi(yaw + math.pi)
        out.append(dict(p, yaw=yaw))
    return out


def smooth_path(path, grid=None, w_data=0.2, w_smooth=0.4, w_obs=0.3, d_max=2.0, iters=200, step=0.5):
    """Gradient smoothing (data + smoothness + obstacle terms), ends and cusps fixed (same update as JavaScript)."""
    n = len(path)
    if n < 3:
        return _with_headings(path)
    x = [p["x"] for p in path]
    y = [p["y"] for p in path]
    fixed = [i == 0 or i == n - 1 or ("dir" in path[i - 1] and path[i].get("dir") != path[i - 1].get("dir"))
             or (i + 1 < n and path[i + 1].get("dir") != path[i].get("dir")) for i in range(n)]
    h = grid.res if grid is not None else 0.1
    clr = (lambda a, b: float(grid.clearance([a], [b])[0])) if grid is not None else None
    for _ in range(iters):
        for i in range(1, n - 1):
            if fixed[i]:
                continue
            gx = w_data * (path[i]["x"] - x[i]) + w_smooth * (x[i - 1] + x[i + 1] - 2 * x[i])
            gy = w_data * (path[i]["y"] - y[i]) + w_smooth * (y[i - 1] + y[i + 1] - 2 * y[i])
            if clr and w_obs > 0:
                d = clr(x[i], y[i])
                if d < d_max:
                    ddx = (clr(x[i] + h, y[i]) - clr(x[i] - h, y[i])) / (2 * h)
                    ddy = (clr(x[i], y[i] + h) - clr(x[i], y[i] - h)) / (2 * h)
                    f = w_obs * (d_max - d) / d_max
                    gx += f * ddx
                    gy += f * ddy
            x[i] += step * gx
            y[i] += step * gy
    return _with_headings([dict(p, x=x[i], y=y[i]) for i, p in enumerate(path)])


def pure_pursuit(pose, target, wheelbase):
    """Same formula as ``core/control.js``."""
    dx, dy = target["x"] - pose["x"], target["y"] - pose["y"]
    lx = dx * math.cos(pose["yaw"]) + dy * math.sin(pose["yaw"])
    ly = -dx * math.sin(pose["yaw"]) + dy * math.cos(pose["yaw"])
    L2 = lx * lx + ly * ly
    return 0.0 if L2 < 1e-6 else math.atan2(2 * wheelbase * ly, L2)


class _PID:
    def __init__(self, kp, ki, kd, limit=math.inf, i_limit=math.inf):
        self.kp, self.ki, self.kd, self.limit, self.i_limit = kp, ki, kd, limit, i_limit
        self.i, self.prev = 0.0, None

    def step(self, err, dt):
        self.i = max(-self.i_limit, min(self.i_limit, self.i + err * dt))
        d = 0.0 if self.prev is None else (err - self.prev) / dt
        self.prev = err
        u = self.kp * err + self.ki * self.i + self.kd * d
        return max(-self.limit, min(self.limit, u))


def follow_path(path, grid=None, v_ref=3.0, dt=0.05, lookahead=2.0, look_gain=0.5, max_time=120.0, goal_tol=0.5):
    """Bicycle model + pure pursuit (on the rear-axle trace) + PID speed, forward only (stops at the first cusp). Same loop as JavaScript."""
    end, cusps = len(path) - 1, 0
    for i in range(1, len(path)):
        if path[i].get("dir", 1) != path[i - 1].get("dir", 1):
            cusps += 1
            if end == len(path) - 1:
                end = i - 1
    P = path[: end + 1]
    goal = P[-1]
    wb = CAR["wheelbase"]
    back = wb / 2
    Rp = [{"x": p["x"] - back * math.cos(p["yaw"]), "y": p["y"] - back * math.sin(p["yaw"])} for p in P]  # rear-axle trace
    st = np.array([P[0]["x"], P[0]["y"], P[0]["yaw"], 0.0, 0.0, 0.0])
    pid = _PID(1.2, 0.1, 0.05, limit=3, i_limit=5)
    traj = [{"t": 0.0, "x": st[0], "y": st[1], "yaw": st[2], "v": st[3], "steer": st[4]}]
    idx, max_cte, reached, t = 0, 0.0, False, 0.0
    while t < max_time:
        pose = {"x": st[0], "y": st[1], "yaw": st[2]}
        bi, bd = idx, math.inf
        for k in range(idx, min(len(P), idx + 60)):
            d = math.hypot(P[k]["x"] - pose["x"], P[k]["y"] - pose["y"])
            if d < bd:
                bi, bd = k, d
        idx = bi
        max_cte = max(max_cte, bd)
        d_goal = math.hypot(goal["x"] - pose["x"], goal["y"] - pose["y"])
        if d_goal <= goal_tol and idx >= len(P) - 3:
            reached = True
            break
        Ld = lookahead + look_gain * st[3]
        rear = {"x": pose["x"] - back * math.cos(pose["yaw"]), "y": pose["y"] - back * math.sin(pose["yaw"]), "yaw": pose["yaw"]}
        ti = idx
        while ti < len(Rp) - 1 and math.hypot(Rp[ti]["x"] - rear["x"], Rp[ti]["y"] - rear["y"]) < Ld:
            ti += 1
        steer = pure_pursuit(rear, Rp[ti], wb)
        v_cmd = min(v_ref, math.sqrt(2 * 1.5 * d_goal))
        accel = pid.step(v_cmd - st[3], dt)
        st = step_bicycle(st, steer, accel, dt)
        t += dt
        traj.append({"t": t, "x": st[0], "y": st[1], "yaw": st[2], "v": st[3], "steer": st[4]})
    mc = min_clearance(grid, traj, footprint(CAR["length"], CAR["width"]))[0] if grid is not None else math.nan
    return {"traj": traj, "reached": reached, "time": t, "max_cte": max_cte, "min_clearance": mc, "cusps": cusps}


def reference_line(pts):
    """Polyline resampled every ~1 m with ``at(s)``, ``to_xy(s, d)``, ``length`` (dict of callables)."""
    P = np.asarray([[p["x"], p["y"]] if isinstance(p, dict) else p for p in pts], float)
    seg = np.hypot(np.diff(P[:, 0]), np.diff(P[:, 1]))
    cum = np.concatenate([[0.0], np.cumsum(seg)])
    L = float(cum[-1])
    n = max(2, int(math.floor(L + 0.5)) + 1)
    s = np.linspace(0, L, n)
    xs, ys = np.interp(s, cum, P[:, 0]), np.interp(s, cum, P[:, 1])
    a = np.r_[0, np.arange(n - 1)]
    b = np.r_[np.arange(1, n), n - 1]
    yaws = np.arctan2(ys[b] - ys[a], xs[b] - xs[a])
    ds = L / (n - 1)

    def at(sv):
        f = max(0.0, min(n - 1.0001, sv / ds))
        i = int(math.floor(f))
        u = f - i
        dyaw = wrap_pi(yaws[i + 1] - yaws[i])
        return float(xs[i] + (xs[i + 1] - xs[i]) * u), float(ys[i] + (ys[i + 1] - ys[i]) * u), float(yaws[i] + dyaw * u)

    def to_xy(sv, d):
        x, y, yaw = at(sv)
        return x - math.sin(yaw) * d, y + math.cos(yaw) * d, yaw

    return {"at": at, "to_xy": to_xy, "length": L}


def _quintic(x0, v0, a0, x1, v1, a1, T):
    T2, T3, T4, T5 = T * T, T ** 3, T ** 4, T ** 5
    A = np.array([[T3, T4, T5], [3 * T2, 4 * T3, 5 * T4], [6 * T, 12 * T2, 20 * T3]])
    b = np.array([x1 - (x0 + v0 * T + 0.5 * a0 * T2), v1 - (v0 + a0 * T), a1 - a0])
    c3, c4, c5 = np.linalg.solve(A, b)
    return [x0, v0, a0 / 2, c3, c4, c5]


def _peval(c, t, order=0):
    s = 0.0
    for k in range(order, len(c)):
        f = 1
        for j in range(order):
            f *= k - j
        s += c[k] * f * t ** (k - order)
    return s


def frenet_plan(ref, state, grid=None, obstacles=(), d_samples=None, t_samples=(3, 4, 5), horizon=5.0, dt=0.2, v_target=None,
                margin=0.3, car=(4.6, 1.9), w=None):
    """Frenet lattice step (same sampling and cost as JavaScript). Returns ``{best, candidates, ms}``."""
    t0 = time.perf_counter()
    d_samples = d_samples if d_samples is not None else [-3 + 0.5 * k for k in range(13)]
    v = state["v"] if v_target is None else v_target
    W = {"jerk": 0.1, "offset": 1.0, "time": 1.0, "clear": 2.0}
    W.update(w or {})
    offs, rad = footprint(car[0], car[1])
    obs_r = [math.hypot(b["len"] / 2, b["wid"] / 2) for b in obstacles]
    cands = []
    for T in t_samples:
        for d_end in d_samples:
            c = _quintic(state["d"], state.get("dd", 0.0), state.get("ddd", 0.0), d_end, 0, 0, T)
            pts, jerk, ok, mclr = [], 0.0, True, math.inf
            k = 0
            t = 0.0
            while t <= horizon + 1e-9:
                tt = min(t, T)
                d = _peval(c, tt)
                s = state["s"] + v * t
                if t <= T:
                    jerk += _peval(c, tt, 3) ** 2 * dt
                x, y, ryaw = ref["to_xy"](s, d)
                dds = _peval(c, tt, 1) / v if (v > 0.1 and t < T) else 0.0
                yaw = ryaw + math.atan(dds)
                cs, sn = math.cos(yaw), math.sin(yaw)
                for o in offs:
                    cx, cy = x + cs * o, y + sn * o
                    if grid is not None:
                        mclr = min(mclr, float(grid.clearance([cx], [cy])[0]) - rad)
                    for b, r in zip(obstacles, obs_r):
                        bx, by = b["x"] + b.get("vx", 0.0) * t, b["y"] + b.get("vy", 0.0) * t
                        mclr = min(mclr, math.hypot(cx - bx, cy - by) - r - rad)
                if mclr < margin:
                    ok = False
                pts.append({"t": t, "s": s, "d": d, "x": x, "y": y, "yaw": yaw})
                k += 1
                t += dt
            cost = W["jerk"] * jerk + W["offset"] * d_end * d_end + W["time"] / T + W["clear"] / max(0.1, mclr) if ok else math.inf
            cands.append({"d_end": d_end, "T": T, "ok": ok, "cost": cost, "min_clear": mclr, "pts": pts})
    best = None
    for c in cands:
        if c["ok"] and (best is None or c["cost"] < best["cost"]):
            best = c
    return {"best": best, "candidates": cands, "ms": (time.perf_counter() - t0) * 1000}
