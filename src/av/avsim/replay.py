"""Deterministic replay of control sequences and conversion of estimates to logs.

``replay_actions`` is what a grader runs: it never executes student code, only
re-simulates the submitted ``(steer, accel)`` rows. ``run_episode`` is the same
loop driven by a policy function (used by the reference solutions and notebooks).
``estimates_to_log`` renders a Day-9 submission next to the hidden truth.
"""
from __future__ import annotations

import math

import numpy as np

from . import metrics as M
from .geometry import wrap_angle
from .log import clean, new_log
from .sensors import SENSOR_NAMES, to_world
from .world import Scenario, actor_dict

__all__ = ["replay_actions", "run_episode", "estimates_to_log", "DriveRecorder", "parking_log", "pack_tracks",
           "save_estimates", "load_estimates"]


# ----------------------------------------------------------------------------- planning and control
class DriveRecorder:
    """Collects per-step information of a ``drive_course`` episode and builds a log.

    Args:
        env: The scenario object.
        label: Optional name shown in the viewer and in comparisons.
    """

    def __init__(self, env, label: str = ""):
        self.env = env
        self.label = label
        self.steps = []  # (obs, plan, hud, cones)

    def record(self, obs, plan=None, hud=None, cones=None):
        """Store what the agent saw and (optionally) what it planned at this step.

        Args:
            obs: Observation returned by ``reset``/``step``.
            plan: Optional ``(n, 2)`` array of planned ``[x, y]`` points (world frame).
            hud: Optional ``{'verdict': str, 'extra': [{'label','value'}]}``.
            cones: Optional list of cones ``{'kind', 'pts': [{'t','x','y','yaw','sx','sy'}]}``.
        """
        self.steps.append((obs, plan, hud, cones))

    def build(self) -> dict:
        """Build the log (call after the episode)."""
        env = self.env
        traj = env.trajectory()
        n = len(traj)
        cte, s = M.cross_track(traj, env.road)
        jerk = np.concatenate([[0, 0], M.jerk_series(traj, env.dt), [0]])[:n]
        if n > 4:
            jerk[:2] = jerk[2]
            jerk[-1] = jerk[-2]
        lat = np.concatenate([[0.0], M.lateral_acceleration(traj, env.dt)])[:n]
        frames = []
        gaps = np.array(env._gap_hist + [np.nan]) if env._gap_hist else np.full(n, np.nan)
        for k in range(n):
            e = traj[k]
            fr = {"t": round(k * env.dt, 3),
                  "ego": {"x": e[0], "y": e[1], "yaw": e[2], "v": e[3], "steer": e[4], "accel": e[5]},
                  "actors": env.actor_truth(k), "meas": [], "tracks": [], "cones": [], "plan": None,
                  "err": {"cte": cte[k], "jerk": jerk[k], "lat_acc": lat[k], "steer": e[4], "speed": e[3]},
                  "hud": {"latencyMs": 0, "extra": [], "verdict": "", "gap": (gaps[k] if np.isfinite(gaps[k]) and gaps[k] < 1e8 else None)}}
            idx = min(k, len(self.steps) - 1)
            if self.steps:
                obs, plan, hud, cones = self.steps[idx]
                for row in obs["actors"]:
                    yaw = math.atan2(row[4], row[3]) if math.hypot(row[3], row[4]) > 1.0 else 0.0
                    fr["tracks"].append({"id": int(row[0]), "x": row[1], "y": row[2], "yaw": yaw, "len": row[5], "wid": row[6],
                                         "status": "confirmed", "label": "", "cov": [0.4, 0.4]})
                if plan is not None and len(plan) > 1:
                    fr["plan"] = {"pts": np.asarray(plan, float)[:, :2].tolist()}
                if hud:
                    fr["hud"].update({k_: v for k_, v in hud.items() if k_ in ("verdict", "extra", "latencyMs")})
                if cones:
                    fr["cones"] = cones
            frames.append(fr)
        events = list(env.events)
        if env.collided:
            events.append({"t": round((n - 1) * env.dt, 2), "label": f"Collision with actor {env.collided_with}"})
        if env.reached:
            events.append({"t": round((n - 1) * env.dt, 2), "label": "Goal reached"})
        if env.collided and frames:
            frames[-1]["hud"]["verdict"] = "COLLISION"
        met = M.score_drive(env, env.dt)
        meta = {"title": "drive_course", "label": self.label}
        return new_log(env.name, env.seed, env.params, env.road.to_dict(), clean(frames), events, met, meta)


def run_episode(env, policy, max_steps: int | None = None, record: bool = True, label: str = ""):
    """Run a policy in a ``drive_course`` env.

    Args:
        env: Scenario from ``Scenario.make('drive_course', seed)``.
        policy: ``policy(obs) -> (steer, accel)`` or ``(steer, accel, extras)`` where ``extras`` is a
            dict with optional ``plan`` (``(n, 2)`` array), ``hud`` and ``cones``.
        max_steps: Step limit (default: until the env says done).
        record: Build a log.
        label: Name for the log.

    Returns:
        dict ``{'traj', 'actions' (n, 2), 'metrics', 'log', 'env'}``.
    """
    obs = env.reset()
    rec = DriveRecorder(env, label) if record else None
    acts = []
    steps = max_steps or env.n_max
    for _ in range(steps):
        out = policy(obs)
        extras = out[2] if len(out) > 2 else {}
        a = (float(out[0]), float(out[1]))
        if rec:
            rec.record(obs, extras.get("plan"), extras.get("hud"), extras.get("cones"))
        obs, done, info = env.step(a)
        acts.append(a)
        if done:
            break
    if rec:
        rec.record(obs)
    res = {"traj": env.trajectory(), "actions": np.array(acts), "metrics": M.score_drive(env, env.dt), "env": env}
    if rec:
        res["log"] = rec.build()
    return res


def replay_actions(scenario: str, seed: int, actions, label: str = "", **params) -> dict:
    """Deterministically replay a sequence of ``(steer_rad, accel_mps2)`` commands.

    This is the only thing a grader does with a Day-10 submission. The replay
    stops at the first collision, off-road event, goal or timeout, exactly like a
    live run; extra rows are ignored. Missing rows (a run that ends early)
    leave the car coasting with zero commands until the time limit.

    Args:
        scenario: ``'drive_course'``.
        seed: Integer seed of the run.
        actions: Array ``(n, 2)``.
        label: Name stored in the log.
        **params: Scenario parameters (must equal those of the original run).

    Returns:
        dict ``{'traj' (n+1, 6), 'metrics', 'log', 'info', 'steps', 'env'}``.
    """
    a = np.asarray(actions, float).reshape(-1, 2)
    env = Scenario.make(scenario, seed, **params)
    if scenario != "drive_course":
        raise ValueError("replay_actions supports 'drive_course'")
    obs = env.reset()
    rec = DriveRecorder(env, label)
    info = {}
    steps = 0
    for k in range(env.n_max):
        act = a[k] if k < len(a) else (0.0, 0.0)
        rec.record(obs)
        obs, done, info = env.step(act)
        steps += 1
        if done:
            break
    rec.record(obs)
    return {"traj": env.trajectory(), "metrics": M.score_drive(env, env.dt), "log": rec.build(), "info": info, "steps": steps, "env": env}


def parking_log(env, path, follow=None, label: str = "") -> dict:
    """Log of a parking path (and optionally the car driving it).

    Args:
        env: ``parking_aa`` scenario.
        path: ``(n, 2|3)`` waypoints.
        follow: Result of ``env.follow(path)`` (its ``traj`` is animated); if ``None`` it is run.
        label: Name.
    """
    if follow is None:
        follow = env.follow(path)
    traj = follow["traj"]
    obst = []
    for r in range(env.H):
        c = 0
        while c < env.W:
            if env.grid[r, c]:
                c2 = c
                while c2 < env.W and env.grid[r, c2]:
                    c2 += 1
                obst.append({"x": (c + c2) / 2 * env.cell, "y": (r + 0.5) * env.cell, "len": (c2 - c) * env.cell, "wid": env.cell})
                c = c2
            else:
                c += 1
    road = {"type": "lot", "width": env.W * env.cell, "height": env.H * env.cell, "cell": env.cell, "obstacles": obst,
            "goal": list(env.goal), "start": list(env.start)}
    pts = np.asarray(path, float)[:, :2].tolist()
    frames = []
    for k, e in enumerate(traj):
        frames.append({"t": round(k * env.dt, 3), "ego": {"x": e[0], "y": e[1], "yaw": e[2], "v": e[3], "steer": e[4], "accel": e[5]},
                       "actors": [], "meas": [], "tracks": [], "cones": [], "plan": {"pts": pts},
                       "err": {"speed": e[3]}, "hud": {"latencyMs": 0, "extra": [], "verdict": ""}})
    met = env.check_path(path)
    met.update({"follow_reached": follow["reached"], "follow_collision": follow["collision"], "follow_max_cte": follow["max_cte"]})
    return new_log("parking_aa", env.seed, env.params, road, clean(frames), [], met, {"title": "parking_aa", "label": label})


# ----------------------------------------------------------------------------- sensor fusion
def pack_tracks(n_steps: int, tracks_per_step, max_tracks: int = 16) -> dict:
    """Pack per-step track lists into the dense ``estimates`` arrays.

    Args:
        n_steps: Number of 20 Hz steps ``N`` of the scenario.
        tracks_per_step: Length-``N`` list; each entry is a list of ``(track_id, x4, P4)`` or
            ``(track_id, x4, P4, nis, nis_dof)`` with ``x4 = [x, y, vx, vy]`` and ``P4`` a ``(4, 4)`` array.
        max_tracks: Slots ``K``.

    Returns:
        dict ``ids (N, K)``, ``x (N, K, 4)``, ``P (N, K, 4, 4)``, ``nis (N, K)``, ``nis_dof (N, K)``.
    """
    ids = np.full((n_steps, max_tracks), -1, int)
    x = np.full((n_steps, max_tracks, 4), np.nan)
    P = np.full((n_steps, max_tracks, 4, 4), np.nan)
    nis = np.full((n_steps, max_tracks), np.nan)
    dof = np.full((n_steps, max_tracks), np.nan)
    for k, lst in enumerate(tracks_per_step):
        for slot, tr in enumerate(lst[:max_tracks]):
            ids[k, slot] = int(tr[0])
            x[k, slot] = tr[1]
            P[k, slot] = tr[2]
            if len(tr) >= 5 and tr[3] is not None:
                nis[k, slot], dof[k, slot] = tr[3], tr[4]
    return {"ids": ids, "x": x, "P": P, "nis": nis, "nis_dof": dof}


def save_estimates(path, estimates: dict, predictions: dict | None = None, diagnosis: dict | None = None):
    """Write ``estimates.npz`` (and optionally predictions and the diagnosis) for submission.

    Keys are stored as ``est_<name>``, ``pred_<name>`` and ``diag_sensor`` / ``diag_type``.
    """
    d = {f"est_{k}": np.asarray(v) for k, v in estimates.items()}
    if predictions:
        d.update({f"pred_{k}": np.asarray(v) for k, v in predictions.items()})
    if diagnosis:
        d["diag_sensor"] = np.array(str(diagnosis.get("sensor", "")))
        d["diag_type"] = np.array(str(diagnosis.get("type", "")))
    np.savez_compressed(path, **d)


def load_estimates(path):
    """Read a file written by :func:`save_estimates` (``allow_pickle`` is never used).

    Returns:
        ``(estimates, predictions or None, diagnosis or None)``.
    """
    z = np.load(path, allow_pickle=False)
    est = {k[4:]: z[k] for k in z.files if k.startswith("est_")}
    pred = {k[5:]: z[k] for k in z.files if k.startswith("pred_")} or None
    diag = {"sensor": str(z["diag_sensor"]), "type": str(z["diag_type"])} if "diag_sensor" in z.files else None
    return est, pred, diag


def estimates_to_log(scenario, estimates: dict, predictions: dict | None = None, diagnosis: dict | None = None,
                     seed: int | None = None, label: str = "", reveal_fault: bool = False, meas_window: float = 0.3,
                     nis_dof: int = 2) -> dict:
    """Render a Day-9 submission with the hidden truth as a viewer log.

    Args:
        scenario: A ``fusion_night`` scenario object, or its name (then give ``seed``).
        estimates: See :func:`avsim.metrics.score_fusion`.
        predictions: Optional predictions (6 s horizon, 0.5 s step).
        diagnosis: Optional ``{'sensor', 'type'}`` (shown in the HUD).
        seed: Seed if ``scenario`` is a name.
        label: Name for the log.
        reveal_fault: Add the true fault to the events (Coach view).
        meas_window: Show measurements of the last ``meas_window`` seconds (fading).
        nis_dof: Used for the NIS bounds drawn in the chart.

    Returns:
        A schema-v1 log dict with ``metrics = score_fusion(...)``.
    """
    env = Scenario.make(scenario, seed) if isinstance(scenario, str) else scenario
    meas = env.measurements()
    truth = env.ground_truth()
    n, dt = env.n, env.dt
    est = {k: np.asarray(v) for k, v in estimates.items()}
    est["ids"] = est["ids"].astype(int)
    met = M.score_fusion(truth, est, predictions, diagnosis, dt)
    matches = M._matches(est, truth, M.ASSOC_GATE_M)
    ego = meas["ego"]
    wpos = np.zeros((len(meas["t"]), 2))
    for code in (0, 1, 2):
        sel = meas["sensor"] == code
        if sel.any():
            wpos[sel] = to_world(meas["ego_pose"][sel], code, meas["z"][sel])
    step_of = np.rint(meas["t_arrive"] / dt).astype(int)
    order = np.argsort(step_of, kind="stable")
    ptr = 0
    window = int(round(meas_window / dt))
    recent = []
    pred = None
    if predictions is not None:
        pred = {"t": np.asarray(predictions["t_issue"], float), "ids": np.asarray(predictions["ids"]), "xy": np.asarray(predictions["xy"], float)}
        if pred["xy"].ndim == 4:
            pred["xy"] = pred["xy"][:, :, None]
    frames = []
    pos_err_run = []
    for k in range(n):
        while ptr < len(order) and step_of[order[ptr]] <= k:
            recent.append((k, order[ptr]))
            ptr += 1
        recent = [(kk, i) for kk, i in recent if k - kk <= window]
        e = ego[k]
        m_out = [{"x": wpos[i, 0], "y": wpos[i, 1], "sensor": SENSOR_NAMES[int(meas["sensor"][i])], "age": (k - kk) * dt}
                 for kk, i in recent]
        tracks, lines, nis_vals, pe, ve = [], [], [], [], []
        slots, _ = M._tracks_at(est, k)
        for s_ in slots:
            x4 = est["x"][k, s_]
            if not np.all(np.isfinite(x4)):
                continue
            a = matches[k].get(int(s_))
            sp = math.hypot(x4[2], x4[3])
            yaw = math.atan2(x4[3], x4[2]) if sp > 1.0 else float(e[3])
            ln, wd = (truth["dims"][a][0], truth["dims"][a][1]) if a is not None else (4.6, 1.9)
            cov = [0.5, 0.5]
            if "P" in est and np.all(np.isfinite(est["P"][k, s_])):
                cov = [math.sqrt(max(est["P"][k, s_, 0, 0], 1e-4)), math.sqrt(max(est["P"][k, s_, 1, 1], 1e-4))]
            tracks.append({"id": int(est["ids"][k, s_]), "x": x4[0], "y": x4[1], "yaw": yaw, "len": ln, "wid": wd, "status": "confirmed",
                           "label": f"#{int(est['ids'][k, s_])}  {sp * 3.6:.0f} km/h", "cov": cov})
            if a is not None:
                tx, ty = truth["pos"][k, a]
                lines.append([x4[0], x4[1], tx, ty])
                pe.append(math.hypot(x4[0] - tx, x4[1] - ty))
                ve.append(math.hypot(x4[2] - truth["vel"][k, a, 0], x4[3] - truth["vel"][k, a, 1]))
            if "nis" in est and np.isfinite(est["nis"][k, s_]):
                nis_vals.append(float(est["nis"][k, s_]))
        err = {"pos_err": float(np.mean(pe)) if pe else None, "vel_err": float(np.mean(ve)) if ve else None,
               "nis": float(np.mean(nis_vals)) if nis_vals else None, "lines": lines, "label": ""}
        if pe:
            pos_err_run.append(float(np.mean(pe)))
        cones = []
        if pred is not None:
            pi = int(np.searchsorted(pred["t"], k * dt + 1e-9, side="right") - 1)
            if pi >= 0 and k * dt - pred["t"][pi] < 0.5 + 1e-9:
                for slot in range(pred["ids"].shape[1]):
                    if pred["ids"][pi, slot] < 0 or not np.all(np.isfinite(pred["xy"][pi, slot])):
                        continue
                    nm = pred["xy"].shape[2]
                    for mi in range(nm):
                        pts = pred["xy"][pi, slot, mi]
                        seq = [{"t": 0.0, "x": pts[0, 0], "y": pts[0, 1], "yaw": 0.0, "sx": 0.2, "sy": 0.2}]
                        seq += [{"t": PRED_STEP * (h + 1), "x": pts[h, 0], "y": pts[h, 1], "yaw": 0.0, "sx": 0.3 + 0.2 * PRED_STEP * (h + 1),
                                 "sy": 0.3 + 0.25 * PRED_STEP * (h + 1)} for h in range(len(pts))]
                        for q in range(len(seq) - 1):
                            seq[q]["yaw"] = math.atan2(seq[q + 1]["y"] - seq[q]["y"], seq[q + 1]["x"] - seq[q]["x"])
                        seq[-1]["yaw"] = seq[-2]["yaw"]
                        cones.append({"kind": "mode", "chosen": mi == 0, "weak": mi > 0, "pts": seq})
        gt_n = int(truth["scorable"][k].sum())
        hud = {"latencyMs": 0, "verdict": "", "extra": [
            {"label": "Tracks", "value": str(len(slots))}, {"label": "Truth in range", "value": str(gt_n)},
            {"label": "Pos err (m)", "value": f"{np.mean(pe):.2f}" if pe else "-", "tone": "estimate"}]}
        frames.append({"t": round(k * dt, 3), "ego": {"x": e[1], "y": e[2], "yaw": e[3], "v": e[4], "steer": 0.0, "accel": 0.0},
                       "actors": env.frame_actors(k), "meas": m_out, "tracks": tracks, "cones": cones, "plan": None, "err": err, "hud": hud})
    events = [dict(ev) for ev in env.events]
    if reveal_fault and env.fault:
        events.append({"t": env.fault["onset"], "label": f"Fault starts: {env.fault['sensor']} {env.fault['type']}"})
    meta = {"title": "fusion_night", "label": label, "nis_bounds": list(M.chi2_bounds(nis_dof, 1))}
    if diagnosis:
        meta["diagnosis"] = diagnosis
    return new_log(env.name, env.seed, env.params, env.road.to_dict(), clean(frames), events, met, meta)


PRED_STEP = M.PRED_DT_S
