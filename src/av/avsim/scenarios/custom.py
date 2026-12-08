"""Custom scenarios from the viewer's scenario editor (``av-sim-scenario`` v1 JSON).

A file saved by the editor (or written by hand, see ``docs/scenario-schema.md``) becomes a
:class:`CustomScenario`: the same gym-style API as ``drive_course`` (``reset``, ``step``,
``observe``, ``trajectory``), so :func:`avsim.replay.run_episode`, :func:`avsim.metrics.score_drive`
and the live loop work unchanged::

    from avsim.scenarios.custom import load_scenario, follow_policy
    from avsim.replay import run_episode

    env = load_scenario("my_scenario.json")
    res = run_episode(env, follow_policy(env), label="built-in driver")
    print(res["metrics"])          # completed, collision, min_gap, cte_rms, jerk_max ...
    write_log(res["log"], "run.json")   # opens in the viewer

Road users follow exactly the rules of the JavaScript loader (``src/scenarios/custom.js``):
lane followers move along the road at a speed profile (``speed`` events move the speed toward a
target at a bounded acceleration), with quintic lane changes (``lane_change`` / ``cut_in``);
route followers (pedestrians, cyclists, or any vehicle) move along a polyline and stop at its
end. Nobody exists before its ``spawn`` time. Traffic never reacts to the ego car, so a run is a
pure function of the file and the ego actions.
"""
from __future__ import annotations

import json
import math
import os

import numpy as np

from ..road import Road
from ..world import ActorScript, register
from .drive_course import DriveCourse

__all__ = ["CustomScenario", "load_scenario", "normalize_scenario", "follow_policy", "KINDS", "SCENARIO_FORMAT"]

SCENARIO_FORMAT = "av-sim-scenario"
SCENARIO_VERSION = 1
FAR = 1.0e6  # where an actor waits before it appears (outside every check)

KINDS = {
    "car": dict(len=4.6, wid=1.9, hgt=1.5, role="traffic"),
    "truck": dict(len=12.0, wid=2.5, hgt=3.6, role="truck"),
    "bus": dict(len=12.0, wid=2.55, hgt=3.2, role="bus"),
    "cyclist": dict(len=1.8, wid=0.6, hgt=1.72, role="cyclist"),
    "pedestrian": dict(len=0.6, wid=0.6, hgt=1.75, role="pedestrian"),
}


def _num(v, d):
    return float(v) if isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(v) else d


def _clamp(v, a, b):
    return max(a, min(b, v))


def smooth5(u):
    """Quintic smooth-step 0 -> 1 (scalar)."""
    x = _clamp(u, 0.0, 1.0)
    return x * x * x * (10 - 15 * x + 6 * x * x)


def normalize_scenario(raw: dict) -> dict:
    """Validate a scenario dict and fill defaults (same rules as the JavaScript ``normalizeScenario``).

    Raises:
        ValueError: listing every problem.
    """
    if not isinstance(raw, dict):
        raise ValueError("A scenario must be a JSON object.")
    bad = []
    if raw.get("format", SCENARIO_FORMAT) != SCENARIO_FORMAT:
        bad.append(f"format must be {SCENARIO_FORMAT!r}")
    if raw.get("version", SCENARIO_VERSION) != SCENARIO_VERSION:
        bad.append(f"unsupported version {raw.get('version')!r}")
    r = raw.get("road") or {}
    rtype = r.get("type", "straight")
    lanes = int(_clamp(round(_num(r.get("lanes"), 3)), 1, 6))
    lw = _clamp(_num(r.get("laneWidth"), 3.7), 2.5, 5.0)
    if rtype == "straight":
        road = {"type": "straight", "length": _clamp(_num(r.get("length"), 400.0), 50.0, 3000.0), "lanes": lanes, "laneWidth": lw, "x0": _num(r.get("x0"), 0.0)}
        road_len = road["length"]
    elif rtype == "polyline":
        xs, ys = r.get("xs"), r.get("ys")
        if not (isinstance(xs, list) and isinstance(ys, list) and len(xs) == len(ys) >= 2):
            bad.append("road.xs and road.ys must be equally long number lists (centre line every 1 m)")
            xs, ys = [0.0, 1.0], [0.0, 0.0]
        road = {"type": "polyline", "xs": [float(v) for v in xs], "ys": [float(v) for v in ys], "lanes": lanes, "laneWidth": lw}
        road_len = len(xs) - 1
    else:
        bad.append(f"road.type must be 'straight' or 'polyline', got {rtype!r}")
        road, road_len = {"type": "straight", "length": 400.0, "lanes": 3, "laneWidth": 3.7, "x0": 0.0}, 400.0

    def lane_ok(lane, where):
        if not isinstance(lane, int) or not 0 <= lane < lanes:
            bad.append(f"{where}: lane must be an integer 0..{lanes - 1}")

    e = raw.get("ego") or {}
    ego = {"lane": int(round(_num(e.get("lane"), min(1, lanes - 1)))), "s": _num(e.get("s"), 0.0),
           "speed": _clamp(_num(e.get("speed"), 15.0), 0.0, 45.0)}
    ego["target_speed"] = _clamp(_num(e.get("target_speed"), ego["speed"]), 0.0, 45.0)
    lane_ok(ego["lane"], "ego")
    actors, ids = [], set()
    for i, a in enumerate(raw.get("actors") or []):
        w = f"actors[{i}]"
        if not isinstance(a, dict):
            bad.append(f"{w} must be an object")
            continue
        kind = a.get("kind") if a.get("kind") in KINDS else None
        if kind is None:
            bad.append(f"{w}: kind must be one of {', '.join(KINDS)}")
        aid = a.get("id")
        if not (isinstance(aid, int) and not isinstance(aid, bool) and aid > 0):
            bad.append(f"{w}: id must be a positive integer")
            aid = i + 1
        elif aid in ids:
            bad.append(f"{w}: duplicate id {aid}")
        ids.add(aid)
        route = [[float(p[0]), float(p[1])] for p in (a.get("route") or []) if isinstance(p, (list, tuple)) and len(p) >= 2
                 and all(isinstance(q, (int, float)) and math.isfinite(q) for q in p[:2])]
        if a.get("route") and len(route) < 2:
            bad.append(f"{w}: route needs at least 2 [x, y] points")
        out = {"id": aid, "kind": kind or "car", "spawn": max(0.0, _num(a.get("spawn"), 0.0)), "speed": _clamp(_num(a.get("speed"), 10.0), 0.0, 50.0)}
        if len(route) >= 2:
            out["route"] = route
        else:
            out["lane"] = int(round(_num(a.get("lane"), 0)))
            out["s"] = _num(a.get("s"), 30.0)
            lane_ok(out["lane"], w)
        events = []
        for j, ev in enumerate(a.get("events") or []):
            we = f"{w}.events[{j}]"
            if not isinstance(ev, dict) or _num(ev.get("t"), None) is None:
                bad.append(f"{we}: needs a numeric t")
                continue
            if ev.get("type") in ("lane_change", "cut_in"):
                if "route" in out:
                    bad.append(f"{we}: lane changes need a lane follower (no route)")
                    continue
                lane = int(round(_num(ev.get("lane"), -1)))
                lane_ok(lane, we)
                events.append({"type": ev["type"], "t": float(ev["t"]), "lane": lane, "duration": _clamp(_num(ev.get("duration"), 3.0), 0.5, 15.0)})
            elif ev.get("type") == "speed":
                events.append({"type": "speed", "t": float(ev["t"]), "speed": _clamp(_num(ev.get("speed"), out["speed"]), 0.0, 50.0),
                               "accel": _clamp(_num(ev.get("accel"), 3.0), 0.1, 10.0)})
            else:
                bad.append(f"{we}: type must be lane_change, cut_in or speed")
        out["events"] = sorted(events, key=lambda q: q["t"])
        actors.append(out)
    if bad:
        raise ValueError("Scenario problems: " + "; ".join(bad) + ".")
    name = raw.get("name").strip()[:80] if isinstance(raw.get("name"), str) and raw.get("name").strip() else "custom"
    sc = {"format": SCENARIO_FORMAT, "version": SCENARIO_VERSION, "name": name, "seed": raw["seed"] if isinstance(raw.get("seed"), int) else 1,
          "duration": _clamp(_num(raw.get("duration"), 20.0), 2.0, 300.0), "goal_s": _clamp(_num(raw.get("goal_s"), min(road_len - 30, 250.0)), 10.0, road_len),
          "road": road, "ego": ego, "actors": actors}
    if isinstance(raw.get("description"), str):
        sc["description"] = raw["description"][:500]
    return sc


def scenario_road(sc: dict) -> Road:
    """Road of a normalised scenario (centre line every 1 m)."""
    r = sc["road"]
    if r["type"] == "straight":
        n = int(round(r["length"])) + 1
        return Road(r["x0"] + np.arange(n, dtype=float), np.zeros(n), r["lanes"], r["laneWidth"], 1.0)
    return Road(np.asarray(r["xs"], float), np.asarray(r["ys"], float), r["lanes"], r["laneWidth"], 1.0)


def _speed_profile(a, n, dt, k0):
    vs = np.zeros(n)
    ev = [e for e in a["events"] if e["type"] == "speed"]
    v = tgt = a["speed"]
    lim, ei = 3.0, 0
    for k in range(k0, n):
        t = k * dt
        while ei < len(ev) and t >= ev[ei]["t"] - 1e-9:
            tgt, lim = ev[ei]["speed"], ev[ei]["accel"]
            ei += 1
        v += _clamp(tgt - v, -lim * dt, lim * dt)
        vs[k] = v
    return vs


def actor_track(road: Road, a: dict, n: int, dt: float = 0.05):
    """Pre-computed track of one actor: ``(present, x, y, yaw, v)`` arrays of length ``n`` (mirrors ``actorTrack`` in JS)."""
    x, y, yaw, v = (np.zeros(n) for _ in range(4))
    present = np.zeros(n, bool)
    k0 = max(0, math.ceil(a["spawn"] / dt - 1e-9))
    if k0 >= n:
        return present, x, y, yaw, v
    vs = _speed_profile(a, n, dt, k0)
    s = np.zeros(n)
    s[k0] = 0.0 if "route" in a else a["s"]
    for k in range(k0 + 1, n):
        s[k] = s[k - 1] + 0.5 * (vs[k] + vs[k - 1]) * dt
    if "route" in a:
        P = a["route"]
        cum = [0.0]
        for i in range(1, len(P)):
            cum.append(cum[-1] + math.hypot(P[i][0] - P[i - 1][0], P[i][1] - P[i - 1][1]))
        total, seg = cum[-1], 0
        for k in range(k0, n):
            sk = min(s[k], total)
            while seg < len(P) - 2 and cum[seg + 1] < sk:
                seg += 1
            L = (cum[seg + 1] - cum[seg]) or 1.0
            u = _clamp((sk - cum[seg]) / L, 0.0, 1.0)
            x[k] = P[seg][0] + (P[seg + 1][0] - P[seg][0]) * u
            y[k] = P[seg][1] + (P[seg + 1][1] - P[seg][1]) * u
            yaw[k] = math.atan2(P[seg + 1][1] - P[seg][1], P[seg + 1][0] - P[seg][0])
            v[k] = 0.0 if s[k] >= total else vs[k]
            present[k] = True
        return present, x, y, yaw, v
    cur = float(road.lane_d(a["lane"]))
    d = np.full(n, cur)
    t = np.arange(n) * dt
    for ev in a["events"]:
        if ev["type"] not in ("lane_change", "cut_in"):
            continue
        to = float(road.lane_d(ev["lane"]))
        u = (t - ev["t"]) / ev["duration"]
        m = u > 0
        d[m] = cur + (to - cur) * np.array([smooth5(q) for q in u[m]])
        cur = to
    px, py, ryaw = road.to_xy(s, d)
    for k in range(k0, n):
        kp, kn = max(k0, k - 1), min(n - 1, k + 1)
        span = (kn - kp) * dt or dt
        ddot = (d[kn] - d[kp]) / span
        x[k], y[k] = px[k], py[k]
        yaw[k] = ryaw[k] + math.atan2(ddot, max(vs[k], 0.5))
        v[k] = math.hypot(vs[k], ddot)
        present[k] = True
    return present, x, y, yaw, v


@register("custom")
class CustomScenario(DriveCourse):
    """A scenario built from an ``av-sim-scenario`` JSON; same API as ``drive_course``.

    Args:
        seed: Seed (the file's ``seed`` is used when created with :func:`load_scenario`; it only
            changes the perception noise, the traffic is fully scripted).
        scenario: The scenario dict (normalised on construction).
        perception_noise: Scale of the observation noise (default 1.0).

    The episode ends at the goal (``goal_s`` metres from the ego start), on a collision, when the
    car leaves the road, or at ``duration`` seconds.
    """

    def __init__(self, seed: int = 1, scenario: dict | None = None, perception_noise: float = 1.0, **kw):
        if scenario is None:
            raise ValueError("CustomScenario needs scenario=<dict> (see load_scenario)")
        sc = normalize_scenario(scenario)
        # Scenario.__init__ (skip DriveCourse.__init__, which builds its own road and traffic)
        self.seed = int(seed)
        self.params = {"scenario": sc["name"], "perception_noise": perception_noise}
        self.scenario = sc
        self.pn = float(perception_noise)
        self.road = scenario_road(sc)
        self.t_max = float(sc["duration"])
        self.s0 = float(sc["ego"]["s"])
        self.goal_s = self.s0 + float(sc["goal_s"])
        self.traffic = bool(sc["actors"])
        self.n_max = int(round(self.t_max / self.dt)) + 1
        self._layout()
        self._reset_state()

    def _layout(self):
        sc, n, dt = self.scenario, self.n_max + 1, self.dt
        self.actors, self.events, self._present = [], [], []
        for a in sc["actors"]:
            present, x, y, yaw, v = actor_track(self.road, a, n, dt)
            K = KINDS[a["kind"]]
            xs, ys = np.where(present, x, FAR + a["id"] * 100.0), np.where(present, y, FAR)
            self.actors.append(ActorScript(int(a["id"]), K["role"], xs, ys, yaw, v, K["len"], K["wid"], K["hgt"]))
            self._present.append(present)
            if a["spawn"] > 0:
                self.events.append({"t": round(a["spawn"], 2), "label": f"{a['kind']} {a['id']} appears"})
            for e in a["events"]:
                if e["type"] != "speed":
                    self.events.append({"t": round(e["t"], 2), "label": f"{a['kind']} {a['id']} {'cuts in' if e['type'] == 'cut_in' else 'changes lane'}"})
        self.events.sort(key=lambda q: q["t"])

    def _reset_state(self):
        super()._reset_state()
        e = self.scenario["ego"]
        x, y, yaw = self.road.to_xy(e["s"], self.road.lane_d(e["lane"]))
        self.state = np.array([float(x), float(y), float(yaw), float(e["speed"]), 0.0, 0.0])
        self.hist = [self.state.copy()]
        self._hint = float(e["s"])

    def actor_truth(self, k: int):
        """Present actors at step ``k`` in log-schema form (actors that have not appeared are left out)."""
        out = []
        for a, pres in zip(self.actors, self._present):
            kk = min(k, len(pres) - 1)
            if pres[kk]:
                x, y, yaw, v = a.pose(kk)
                out.append({"id": a.id, "role": a.role, "x": round(float(x), 3), "y": round(float(y), 3), "yaw": round(float(yaw), 3),
                            "v": round(float(v), 3), "len": a.length, "wid": a.width, "hgt": a.height})
        return out

    def describe(self) -> dict:
        return {"name": self.name, "seed": self.seed, "params": dict(self.params), "scenario": self.scenario}


def load_scenario(src, seed: int | None = None, **params) -> CustomScenario:
    """Load a scenario saved by the viewer's editor.

    Args:
        src: Path to the JSON file, a JSON string, or an already parsed dict.
        seed: Optional seed override (default: the file's ``seed``).
        **params: Extra arguments for :class:`CustomScenario` (``perception_noise``).

    Returns:
        A :class:`CustomScenario` ready for ``reset`` / ``step`` / ``run_episode``.
    """
    if isinstance(src, dict):
        raw = src
    elif isinstance(src, str) and src.lstrip().startswith("{"):
        raw = json.loads(src)
    else:
        with open(os.fspath(src), "r", encoding="utf-8") as f:
            raw = json.load(f)
    sc = normalize_scenario(raw)
    return CustomScenario(seed=sc["seed"] if seed is None else int(seed), scenario=sc, **params)


def follow_policy(env: CustomScenario):
    """Built-in driver (same law as the viewer's custom scenarios): pure pursuit on the start lane and a
    gap-keeping speed law that slows for anything in the lane ahead (crossing pedestrians included).

    Returns:
        ``policy(obs) -> (steer, accel, extras)`` for :func:`avsim.replay.run_episode`.
    """
    road, sc = env.road, env.scenario
    lane, v_ref, wb = sc["ego"]["lane"], sc["ego"]["target_speed"], 2.8
    dl = float(road.lane_d(lane))

    def policy(obs):
        x, y, yaw, v = (float(q) for q in obs["ego"][:4])
        s = float(obs["frenet"][0])
        ld = 6.0 + 0.4 * v
        tx, ty, _ = road.to_xy(s + ld, dl)
        dx, dy = float(tx) - x, float(ty) - y
        lx, ly = dx * math.cos(yaw) + dy * math.sin(yaw), -dx * math.sin(yaw) + dy * math.cos(yaw)
        steer = math.atan2(2 * wb * ly, lx * lx + ly * ly) if lx * lx + ly * ly > 1e-6 else 0.0
        acc = 0.8 * (v_ref - v)
        lead = None
        for row in obs["actors"]:
            ps, pd, pyaw = road.project(float(row[1]), float(row[2]), s)
            ds, half = ps - s, float(row[6]) / 2 + 1.9 / 2 + 0.3
            if ds <= 0 or ds > 60 or abs(pd - dl) > half:
                continue
            if lead is None or ds < lead[0]:
                vl = float(row[3]) * math.cos(pyaw) + float(row[4]) * math.sin(pyaw)
                lead = (ds, ds - (float(row[5]) + 4.6) / 2, vl)
        if lead is not None:
            acc = min(acc, 0.4 * (lead[1] - (4 + 1.4 * v)) + 0.8 * (lead[2] - v))
        plan = np.stack(road.to_xy(s + np.arange(0, 31, 3.0), np.full(11, dl))[:2], axis=1)
        return steer, _clamp(acc, -6.0, 2.0), {"plan": plan}

    return policy
