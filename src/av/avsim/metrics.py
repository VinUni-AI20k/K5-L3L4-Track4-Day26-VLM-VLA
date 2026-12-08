"""Metrics for the three challenges, plus a ``score_*`` helper per challenge.

Conventions: positions in metres, speeds in m/s, times in seconds, angles in
radians, arrays are NumPy. Lower is better unless the name says otherwise.

Definitions that matter for grading
-----------------------------------
* **ADE / FDE** - average / final displacement error of a prediction over a
  horizon of **6 s** (12 points every 0.5 s). With several modes the best mode is
  used (minADE, minFDE).
* **Miss** - a prediction misses if its (min)FDE at 6 s is larger than **2 m**.
* **NEES** - ``e^T P^-1 e`` with ``e = x_est - x_true`` (state ``[x, y, vx, vy]``).
  **NIS** - ``v^T S^-1 v`` of the filter innovation. Both are compared with
  the two-sided 95 % chi-square interval for their mean (see :func:`chi2_bounds`).
* **MOTA** - ``1 - (FN + FP + IDSW) / GT`` with matching gate 3 m (CLEAR-MOT).
* **Cross-track error** - lateral distance to the centre of the nearest lane.
* **Jerk** - magnitude of the derivative of the acceleration *vector* of the
  ego car (20 Hz finite differences). **Lateral acceleration** is ``v * yaw_rate``.
"""
from __future__ import annotations

import math

import numpy as np

from .assign import linear_sum_assignment

__all__ = [
    "chi2_ppf", "chi2_bounds", "rmse", "nees", "nis", "consistency", "match_tracks", "ade_fde", "miss_rate",
    "mota", "jerk_series", "lateral_acceleration", "cross_track", "control_metrics",
    "score_fusion", "score_drive", "score_parking", "ASSOC_GATE_M", "MISS_THRESHOLD_M", "PRED_HORIZON_S", "PRED_DT_S",
]

CORR_STEPS = 20  # consecutive 20 Hz samples treated as one independent sample in consistency bounds
ASSOC_GATE_M = 3.0
MISS_THRESHOLD_M = 2.0
PRED_HORIZON_S = 6.0
PRED_DT_S = 0.5


# ----------------------------------------------------------------------------- chi-square
def _norm_ppf(p: float) -> float:
    # Acklam's rational approximation of the normal quantile
    a = [-3.969683028665376e+01, 2.209460984245205e+02, -2.759285104469687e+02, 1.383577518672690e+02, -3.066479806614716e+01, 2.506628277459239e+00]
    b = [-5.447609879822406e+01, 1.615858368580409e+02, -1.556989798598866e+02, 6.680131188771972e+01, -1.328068155288572e+01]
    c = [-7.784894002430293e-03, -3.223964580411365e-01, -2.400758277161838e+00, -2.549732539343734e+00, 4.374664141464968e+00, 2.938163982698783e+00]
    d = [7.784695709041462e-03, 3.224671290700398e-01, 2.445134137142996e+00, 3.754408661907416e+00]
    pl = 0.02425
    if p < pl:
        q = math.sqrt(-2 * math.log(p))
        return (((((c[0] * q + c[1]) * q + c[2]) * q + c[3]) * q + c[4]) * q + c[5]) / ((((d[0] * q + d[1]) * q + d[2]) * q + d[3]) * q + 1)
    if p > 1 - pl:
        q = math.sqrt(-2 * math.log(1 - p))
        return -(((((c[0] * q + c[1]) * q + c[2]) * q + c[3]) * q + c[4]) * q + c[5]) / ((((d[0] * q + d[1]) * q + d[2]) * q + d[3]) * q + 1)
    q = p - 0.5
    r = q * q
    return (((((a[0] * r + a[1]) * r + a[2]) * r + a[3]) * r + a[4]) * r + a[5]) * q / (((((b[0] * r + b[1]) * r + b[2]) * r + b[3]) * r + b[4]) * r + 1)


def chi2_ppf(p: float, dof: float) -> float:
    """Chi-square quantile (inverse CDF).

    Exact for 1 and 2 degrees of freedom, Wilson-Hilferty approximation
    otherwise (error below 1 % for dof >= 3); uses SciPy when it is installed.

    Args:
        p: Probability in (0, 1).
        dof: Degrees of freedom (> 0).
    """
    try:  # pragma: no cover
        from scipy.stats import chi2
        return float(chi2.ppf(p, dof))
    except Exception:
        pass
    if dof == 1:
        z = _norm_ppf(0.5 + p / 2)
        return z * z
    if dof == 2:
        return -2.0 * math.log(1.0 - p)
    z = _norm_ppf(p)
    h = 2.0 / (9.0 * dof)
    return dof * (1 - h + z * math.sqrt(h)) ** 3


def chi2_bounds(dof: float, n: int = 1, alpha: float = 0.05):
    """Two-sided interval for the **mean** of ``n`` independent chi-square(dof) values.

    A consistent filter has an average NEES (or NIS) inside this interval 95 %
    of the time (``alpha = 0.05``).

    Args:
        dof: Degrees of freedom of one sample (state or measurement dimension).
        n: Number of averaged samples.
        alpha: Total tail probability.

    Returns:
        ``(lower, upper)`` bounds for the average value (not the sum).
    """
    return chi2_ppf(alpha / 2, dof * n) / n, chi2_ppf(1 - alpha / 2, dof * n) / n


# ----------------------------------------------------------------------------- estimation
def rmse(est, truth) -> float:
    """Root-mean-square of the Euclidean error between two ``(n, d)`` arrays (NaN rows ignored)."""
    e = np.asarray(est, float) - np.asarray(truth, float)
    n = np.linalg.norm(e.reshape(len(e), -1), axis=1)
    n = n[np.isfinite(n)]
    return float(np.sqrt(np.mean(n ** 2))) if len(n) else float("nan")


def nees(err, P):
    """Normalised estimation error squared.

    Args:
        err: ``(..., n)`` estimation errors ``x_est - x_true``.
        P: ``(..., n, n)`` covariance reported by the filter.

    Returns:
        ``(...,)`` array.
    """
    err = np.asarray(err, float)
    P = np.asarray(P, float)
    sol = np.linalg.solve(P, err[..., None])[..., 0]
    return np.sum(err * sol, axis=-1)


def nis(innov, S):
    """Normalised innovation squared ``v^T S^-1 v`` for ``(..., m)`` innovations and ``(..., m, m)`` covariances."""
    return nees(innov, S)


def consistency(values, dof: int, alpha: float = 0.05, corr_steps: int = 1) -> dict:
    """Compare average NEES/NIS with the chi-square interval.

    Args:
        values: 1-D array of NEES or NIS samples (NaN ignored).
        dof: Degrees of freedom of each sample.
        alpha: Tail probability.
        corr_steps: Number of consecutive samples that are strongly correlated (a 20 Hz filter's
            errors stay correlated for about a second, so ``score_fusion`` uses 20): the bounds of the
            mean use ``n / corr_steps`` independent samples.

    Returns:
        dict ``mean``, ``dof``, ``lo``, ``hi`` (bounds of the mean), ``consistent`` (mean in bounds),
        ``frac_inside`` (fraction of single samples inside the 95 % interval) and ``n``.
    """
    v = np.asarray(values, float)
    v = v[np.isfinite(v)]
    n = len(v)
    if n == 0:
        return {"mean": float("nan"), "dof": dof, "lo": float("nan"), "hi": float("nan"), "consistent": False, "frac_inside": 0.0, "n": 0}
    lo, hi = chi2_bounds(dof, max(n // max(corr_steps, 1), 1), alpha)
    lo1, hi1 = chi2_bounds(dof, 1, alpha)
    return {"mean": float(v.mean()), "dof": dof, "lo": lo, "hi": hi, "consistent": bool(lo <= v.mean() <= hi),
            "frac_inside": float(np.mean((v >= lo1) & (v <= hi1))), "n": n}


def match_tracks(est_xy, truth_xy, gate: float = ASSOC_GATE_M):
    """Optimal one-to-one matching of estimates to truth by distance.

    Args:
        est_xy: ``(K, 2)`` estimated positions.
        truth_xy: ``(A, 2)`` true positions.
        gate: Maximum distance (m) for a valid pair.

    Returns:
        List of ``(i_est, j_truth)`` pairs.
    """
    est_xy, truth_xy = np.asarray(est_xy, float), np.asarray(truth_xy, float)
    if len(est_xy) == 0 or len(truth_xy) == 0:
        return []
    d = np.linalg.norm(est_xy[:, None, :] - truth_xy[None, :, :], axis=2)
    cost = np.where(d <= gate, d, 1e6)
    r, c = linear_sum_assignment(cost)
    return [(int(i), int(j)) for i, j in zip(r, c) if d[i, j] <= gate]


def _tracks_at(est, k):
    ids = est["ids"][k]
    ok = ids >= 0
    return np.nonzero(ok)[0], ids[ok]


def _matches(est, truth, gate):
    """Per-step matching with CLEAR-MOT persistence. Returns list per step of dict {slot: actor_index}."""
    N = est["x"].shape[0]
    A = truth["pos"].shape[1]
    prev = {}  # track id -> actor
    out = []
    for k in range(N):
        slots, tids = _tracks_at(est, k)
        sc = np.nonzero(truth["scorable"][k])[0]
        m = {}
        used_a, used_t = set(), set()
        # keep previous correspondences while still inside the gate
        for s_, tid in zip(slots, tids):
            a = prev.get(int(tid))
            if a is not None and a in sc and np.isfinite(est["x"][k, s_, 0]):
                if np.linalg.norm(est["x"][k, s_, :2] - truth["pos"][k, a]) <= gate and a not in used_a:
                    m[int(s_)] = int(a)
                    used_a.add(a)
                    used_t.add(int(s_))
        rest_s = [int(s_) for s_ in slots if int(s_) not in used_t and np.isfinite(est["x"][k, s_, 0])]
        rest_a = [int(a) for a in sc if int(a) not in used_a]
        if rest_s and rest_a:
            pairs = match_tracks(est["x"][k, rest_s, :2], truth["pos"][k, rest_a], gate)
            for i, j in pairs:
                m[rest_s[i]] = rest_a[j]
        out.append(m)
        for s_, a in m.items():
            prev[int(est["ids"][k, s_])] = a
    return out


def mota(est, truth, gate: float = ASSOC_GATE_M) -> dict:
    """Simple CLEAR-MOT summary.

    Args:
        est: Estimates dict (``ids (N, K)``, ``x (N, K, 4)``).
        truth: Ground-truth dict from ``ground_truth()``; only ``scorable`` actors count.
        gate: Matching gate (m).

    Returns:
        dict ``mota``, ``fn``, ``fp``, ``id_switches``, ``gt`` (ground-truth instances), ``recall``,
        ``precision``, ``occluded_recall`` (recall while the actor is >= 50 % occluded).
    """
    M = _matches(est, truth, gate)
    fn = fp = idsw = gt = tp = 0
    occ_gt = occ_tp = 0
    last = {}
    for k, m in enumerate(M):
        sc = np.nonzero(truth["scorable"][k])[0]
        gt += len(sc)
        slots, _ = _tracks_at(est, k)
        matched_a = set(m.values())
        tp += len(matched_a)
        fn += len(sc) - len(matched_a)
        for s_ in slots:
            if int(s_) in m or not np.isfinite(est["x"][k, s_, 0]):
                continue
            # a track on a real actor outside the scored region is neither a hit nor a false positive
            if np.min(np.linalg.norm(truth["pos"][k] - est["x"][k, s_, :2], axis=1)) > gate:
                fp += 1
        for a in sc:
            if truth["occluded"][k, a] >= 0.5:
                occ_gt += 1
                occ_tp += int(a in matched_a)
        for s_, a in m.items():
            tid = int(est["ids"][k, s_])
            if a in last and last[a] != tid:
                idsw += 1
            last[a] = tid
    return {"mota": float(1.0 - (fn + fp + idsw) / max(gt, 1)), "fn": int(fn), "fp": int(fp), "id_switches": int(idsw), "gt": int(gt),
            "recall": float(tp / max(gt, 1)), "precision": float(tp / max(tp + fp, 1)),
            "occluded_recall": float(occ_tp / occ_gt) if occ_gt else float("nan")}


def ade_fde(pred_xy, true_xy):
    """Displacement errors of prediction(s) against the true future.

    Args:
        pred_xy: ``(H, 2)`` or ``(M, H, 2)`` predicted positions (M modes).
        true_xy: ``(H, 2)`` true positions.

    Returns:
        ``(ade, fde)``: with several modes the best (smallest) of each (minADE, minFDE).
    """
    p = np.asarray(pred_xy, float)
    if p.ndim == 2:
        p = p[None]
    d = np.linalg.norm(p - np.asarray(true_xy, float)[None], axis=2)  # (M, H)
    return float(d.mean(axis=1).min()), float(d[:, -1].min())


def miss_rate(fdes, threshold: float = MISS_THRESHOLD_M) -> float:
    """Fraction of predictions whose final displacement error exceeds ``threshold`` (default 2 m)."""
    f = np.asarray(fdes, float)
    f = f[np.isfinite(f)]
    return float(np.mean(f > threshold)) if len(f) else float("nan")


def _score_predictions(pred, truth, est, matches, dt):
    t_issue, ids, xy = np.asarray(pred["t_issue"], float), np.asarray(pred["ids"]), np.asarray(pred["xy"], float)
    if xy.ndim == 4:  # (P, K, H, 2) -> single mode
        xy = xy[:, :, None]
    H = xy.shape[3]
    step = int(round(PRED_DT_S / dt))
    ades, fdes = [], []
    N = truth["pos"].shape[0]
    for p, ti in enumerate(t_issue):
        k = int(round(ti / dt))
        if k >= N or k + H * step >= N:
            continue
        m = matches[k]
        for slot in range(ids.shape[1]):
            if ids[p, slot] < 0 or not np.all(np.isfinite(xy[p, slot])):
                continue
            # find the estimate slot with the same track id at that step, then its truth actor
            hit = np.nonzero(est["ids"][k] == ids[p, slot])[0]
            if len(hit) == 0 or int(hit[0]) not in m:
                continue
            a = m[int(hit[0])]
            fut = truth["pos"][k + step * np.arange(1, H + 1), a]
            ade, fde = ade_fde(xy[p, slot], fut)
            ades.append(ade)
            fdes.append(fde)
    return ades, fdes


# ----------------------------------------------------------------------------- control
def jerk_series(traj, dt: float = 0.05):
    """Jerk magnitude (m/s^3) of the ego car, length ``n - 3`` for ``n`` states.

    Args:
        traj: ``(n, >=4)`` array ``[x, y, yaw, v, ...]``.
        dt: Step.
    """
    t = np.asarray(traj, float)
    vel = np.stack([t[:, 3] * np.cos(t[:, 2]), t[:, 3] * np.sin(t[:, 2])], axis=1)
    acc = np.diff(vel, axis=0) / dt
    jerk = np.diff(acc, axis=0) / dt
    return np.linalg.norm(jerk, axis=1)


def lateral_acceleration(traj, dt: float = 0.05):
    """``v * yaw_rate`` (m/s^2), length ``n - 1``."""
    t = np.asarray(traj, float)
    yr = np.diff(np.unwrap(t[:, 2])) / dt
    return t[1:, 3] * yr


def cross_track(traj, road):
    """Signed distance to the centre of the nearest lane for every state, and the arclength ``s``."""
    t = np.asarray(traj, float)
    s, d, _ = road.project(t[:, 0], t[:, 1])
    return d - np.asarray(road.lane_d(road.lane_index(d)), float), s


def control_metrics(traj, road, dt: float = 0.05) -> dict:
    """Ride and tracking metrics for a trajectory.

    Returns:
        dict with ``cte_rms``, ``cte_max``, ``lane_keep_frac`` (share of time within 0.5 m of a lane
        centre), ``jerk_max``, ``jerk_mean``, ``lat_acc_max``, ``speed_mean``, ``duration``.
    """
    t = np.asarray(traj, float)
    cte, s = cross_track(t, road)
    j = jerk_series(t, dt)
    la = lateral_acceleration(t, dt)
    return {"cte_rms": float(np.sqrt(np.mean(cte ** 2))), "cte_max": float(np.max(np.abs(cte))),
            "lane_keep_frac": float(np.mean(np.abs(cte) < 0.5)), "jerk_max": float(j.max()) if len(j) else 0.0,
            "jerk_mean": float(j.mean()) if len(j) else 0.0, "lat_acc_max": float(np.max(np.abs(la))) if len(la) else 0.0,
            "speed_mean": float(t[:, 3].mean()), "duration": float((len(t) - 1) * dt)}


# ----------------------------------------------------------------------------- score helpers
def score_fusion(truth: dict, estimates: dict, predictions: dict | None = None, diagnosis: dict | None = None,
                 dt: float = 0.05) -> dict:
    """Score a Day-9 submission by recomputing everything from the files.

    Args:
        truth: ``Scenario.ground_truth()`` for the same seed.
        estimates: ``ids (N, K)`` int track ids (-1 = empty slot), ``x (N, K, 4)`` ``[x, y, vx, vy]``
            (world frame, NaN where empty); optional ``P (N, K, 4, 4)`` covariance and
            ``nis (N, K)`` + ``nis_dof (N, K)`` innovation statistics (NaN where no update).
        predictions: optional ``t_issue (P,)`` (multiples of 0.5 s), ``ids (P, K)`` and
            ``xy (P, K, M, H, 2)`` (``H = 12`` points every 0.5 s, i.e. 6 s) or ``(P, K, H, 2)``.
        diagnosis: optional ``{'sensor': 'radar', 'type': 'bias'}``.
        dt: Simulation step.

    Returns:
        A flat dict of floats/bools: ``rmse_pos``, ``rmse_vel``, ``mota``, ``recall``, ``occluded_recall``,
        ``id_switches``, ``fp``, ``fn``, ``nees_mean``, ``nees_frac_inside``, ``nees_consistent``, ``nis_mean`` (mean of NIS/dof),
        ``nis_frac_inside``, ``nis_consistent``, ``ade``, ``fde``, ``miss_rate``, ``diag_sensor_ok``, ``diag_type_ok``, ``n_matched``.
    """
    est = {k: np.asarray(v) for k, v in estimates.items()}
    est["ids"] = est["ids"].astype(int)
    matches = _matches(est, truth, ASSOC_GATE_M)
    ep, tp_, ev, tv, e4, P4 = [], [], [], [], [], []
    for k, m in enumerate(matches):
        for slot, a in m.items():
            x = est["x"][k, slot]
            ep.append(x[:2])
            tp_.append(truth["pos"][k, a])
            ev.append(x[2:4])
            tv.append(truth["vel"][k, a])
            if "P" in est and np.all(np.isfinite(est["P"][k, slot])):
                e4.append(np.concatenate([x[:2] - truth["pos"][k, a], x[2:4] - truth["vel"][k, a]]))
                P4.append(est["P"][k, slot])
    out = {"rmse_pos": rmse(ep, tp_), "rmse_vel": rmse(ev, tv), "n_matched": len(ep)}
    out.update({k: v for k, v in mota(est, truth).items()})
    if e4:
        ne = nees(np.array(e4), np.array(P4))
        c = consistency(ne, 4, corr_steps=CORR_STEPS)
        out.update({"nees_mean": c["mean"], "nees_lo": c["lo"], "nees_hi": c["hi"], "nees_consistent": c["consistent"],
                    "nees_frac_inside": c["frac_inside"]})
    else:
        out.update({"nees_mean": float("nan"), "nees_consistent": False})
    if "nis" in est:
        v = est["nis"].astype(float)
        dof = est["nis_dof"].astype(float) if "nis_dof" in est else np.full_like(v, 2.0)
        ok = np.isfinite(v) & np.isfinite(dof)
        if ok.any():
            # normalise by dof so different sensors can be pooled: mean(nis/dof) should be near 1
            ratio = float(np.mean(v[ok] / dof[ok]))
            d0 = float(np.round(np.mean(dof[ok])))
            lo, hi = chi2_bounds(d0, max(int(ok.sum()) // CORR_STEPS, 1))
            lo1 = np.array([chi2_bounds(d, 1)[0] for d in np.unique(dof[ok])])
            hi1 = np.array([chi2_bounds(d, 1)[1] for d in np.unique(dof[ok])])
            ds = np.unique(dof[ok])
            inside = np.zeros(ok.sum(), bool)
            vv, dd = v[ok], dof[ok]
            for d, l1, h1 in zip(ds, lo1, hi1):
                m = dd == d
                inside[m] = (vv[m] >= l1) & (vv[m] <= h1)
            out.update({"nis_mean": ratio, "nis_lo": lo / d0, "nis_hi": hi / d0, "nis_consistent": bool(lo / d0 <= ratio <= hi / d0),
                        "nis_frac_inside": float(inside.mean()), "nis_n": int(ok.sum())})
    out.setdefault("nis_mean", float("nan"))
    out.setdefault("nis_consistent", False)
    if predictions is not None:
        ades, fdes = _score_predictions(predictions, truth, est, matches, dt)
        out.update({"ade": float(np.mean(ades)) if ades else float("nan"), "fde": float(np.mean(fdes)) if fdes else float("nan"),
                    "miss_rate": miss_rate(fdes), "n_predictions": len(ades)})
    if diagnosis is not None and truth.get("fault"):
        out["diag_sensor_ok"] = diagnosis.get("sensor") == truth["fault"]["sensor"]
        out["diag_type_ok"] = diagnosis.get("type") == truth["fault"]["type"]
    return out


def score_drive(env, dt: float = 0.05) -> dict:
    """Score a finished (or replayed) ``drive_course`` run.

    Args:
        env: The scenario object after the run (it holds the trajectory and flags).
        dt: Step.

    Returns:
        dict: ``completed``, ``collision``, ``off_road``, ``reason``, ``time_to_complete`` (s, ``None`` if not
        completed), ``min_gap`` (closest bumper distance to any actor, m), ``progress_m``, ``progress_frac``,
        ``partial`` (the run ended before the goal: CTE, jerk and speed describe only the driven part,
        ``duration`` says how long) plus everything from :func:`control_metrics`.
    """
    traj = env.trajectory()
    m = control_metrics(traj, env.road, dt)
    s_end = float(env.road.project(traj[-1, 0], traj[-1, 1])[0])
    m.update({"completed": bool(env.reached), "collision": bool(env.collided), "off_road": bool(env.off_road),
              "reason": env.reason, "time_to_complete": float((len(traj) - 1) * dt) if env.reached else None,
              "min_gap": float(env.gap_min) if env.gap_min < 1e8 else float("nan"), "progress_m": s_end,
              "progress_frac": float(min(s_end / env.goal_s, 1.0)), "partial": not bool(env.reached)})
    return m


def score_parking(env, path, reference_length: float | None = None, follow: bool = True) -> dict:
    """Score an A* / Hybrid-A* path in ``parking_aa``.

    Args:
        env: A ``parking_aa`` scenario.
        path: ``(n, 2)`` or ``(n, 3)`` waypoints.
        reference_length: Optional length of a reference path (m) for the optimality ratio.
        follow: Also run the built-in pure-pursuit path-follow check.

    Returns:
        dict from ``check_path`` plus ``length_ratio`` and, if ``follow``, ``follow_reached``,
        ``follow_collision``, ``follow_max_cte``.
    """
    out = dict(env.check_path(path))
    if reference_length:
        out["length_ratio"] = out["length_m"] / reference_length
    if follow and out["valid"]:
        f = env.follow(path)
        out.update({"follow_reached": f["reached"], "follow_collision": f["collision"], "follow_max_cte": f["max_cte"], "follow_time": f["time"]})
    return out
