"""Drive a tracker over a Day-9 measurement stream (reorder buffer, time stamps, output packing).

The runner is public (students use it unchanged): a student only writes the
``Tracker`` class (``predict``, ``update``, ``prune``, ``tracks``); see
``docs/python-api.md``. It

1. collects measurements as they *arrive* (sensors have different latency),
2. releases them in **time-stamp order** once they are older than ``lag`` seconds
   (``lag = 0`` processes them on arrival in arrival order),
3. applies optional corrections found by a diagnosis (``fix``),
4. calls ``tracker.predict`` / ``tracker.update`` for each scan, ``tracker.prune`` and
   ``tracker.tracks`` once per 20 Hz step, and packs the output arrays.
"""
from __future__ import annotations

import math

import numpy as np

__all__ = ["run_tracker", "ego_pose_at"]


def ego_pose_at(ego, t):
    """Interpolate the ego odometry array ``(N, 6)`` ``[t, x, y, yaw, v, yaw_rate]`` at time ``t``.

    Returns:
        ``(x, y, yaw, vx, vy)`` (velocity along the heading).
    """
    dt = ego[1, 0] - ego[0, 0]
    f = min(max(t / dt, 0.0), len(ego) - 1.0001)
    i = int(f)
    u = f - i
    a, b = ego[i], ego[i + 1]
    yaw = a[3] + (b[3] - a[3]) * u
    v = a[4] + (b[4] - a[4]) * u
    return (a[1] + (b[1] - a[1]) * u, a[2] + (b[2] - a[2]) * u, yaw, v * math.cos(yaw), v * math.sin(yaw))


def run_tracker(tracker, meas: dict, lag: float = 0.15, fix: dict | None = None, max_tracks: int = 16,
                time_source: str = "stamp"):
    """Run ``tracker`` over ``meas`` (from ``Scenario.measurements()``).

    Args:
        tracker: Object with ``predict(t)``, ``update(sensor, t, z, ego) -> list``, ``prune(t)``
            and ``tracks(t) -> [(id, x4, P4), ...]``.
        meas: Measurement stream.
        lag: Reorder-buffer delay (s); must exceed the largest latency difference between sensors
            (and any latency you compensate with ``fix``).
        fix: ``{sensor_code: {'bias': (3,) array or None, 'scale': float, 'tau': s, 'onset': t0}}``;
            measurements stamped after ``onset`` get ``bias`` subtracted, the range divided by
            ``scale`` and the stamp moved back by ``tau``.
        max_tracks: Slots ``K`` of the output arrays.
        time_source: ``'stamp'`` (use the time stamps) or ``'arrival'`` (naive: pretend each
            measurement was taken when it arrived).

    Returns:
        ``(estimates, diag)``. ``estimates``: ``ids (N, K)``, ``x (N, K, 4)``, ``P (N, K, 4, 4)``,
        ``nis (N, K)`` (mean NIS of the updates of that step, NaN if none), ``nis_dof (N, K)``.
        ``diag``: dict of arrays, one row per associated measurement: ``t``, ``sensor``, ``tid``,
        ``nis``, ``dof``, ``nu (R, 3)``, ``sd (R, 3)``, ``x (R, 4)`` (NaN padded).
    """
    fix = fix or {}
    N, dt = meas["n_steps"], meas["dt"]
    ego = meas["ego"]
    t_stamp, t_arr, sensor, Z = meas["t"], meas["t_arrive"], meas["sensor"], meas["z"]
    ids = np.full((N, max_tracks), -1, int)
    X = np.full((N, max_tracks, 4), np.nan)
    P_out = np.full((N, max_tracks, 4, 4), np.nan)
    NIS = np.full((N, max_tracks), np.nan)
    DOF = np.full((N, max_tracks), np.nan)
    d_t, d_s, d_id, d_nis, d_dof, d_nu, d_sd, d_x = [], [], [], [], [], [], [], []
    slot_of: dict = {}
    buf: list = []
    ptr, M = 0, len(t_arr)
    for k in range(N):
        tk = k * dt
        while ptr < M and t_arr[ptr] <= tk + 1e-9:
            z = Z[ptr].copy()
            s = int(sensor[ptr])
            ts = float(t_stamp[ptr]) if time_source == "stamp" else float(t_arr[ptr])
            f = fix.get(s)
            if f and ts >= f.get("onset", 0.0):
                if f.get("bias") is not None:
                    b = np.nan_to_num(np.asarray(f["bias"], float))
                    z[: len(b)] = z[: len(b)] - b
                if f.get("scale", 1.0) != 1.0 and s != 0:
                    z[0] = z[0] / f["scale"]
                ts -= f.get("tau", 0.0)
            buf.append((ts, s, z))
            ptr += 1
        rel = tk - lag
        ready = [b for b in buf if b[0] <= rel + 1e-9]
        if ready:
            buf = [b for b in buf if b[0] > rel + 1e-9]
            scans: dict = {}
            for ts, s, z in ready:
                scans.setdefault((round(ts, 6), s), []).append(z)
            nis_acc: dict = {}
            for (ts, s), zs in sorted(scans.items()):
                tracker.predict(ts)
                recs = tracker.update(s, ts, np.array(zs), ego_pose_at(ego, ts))
                for tid, nis, dof, nu, sd, x4 in recs:
                    nis_acc.setdefault(tid, []).append((nis, dof))
                    d_t.append(ts), d_s.append(s), d_id.append(tid), d_nis.append(nis), d_dof.append(dof)
                    d_nu.append(np.pad(np.asarray(nu, float), (0, 3 - len(nu)), constant_values=np.nan))
                    d_sd.append(np.pad(np.asarray(sd, float), (0, 3 - len(sd)), constant_values=np.nan))
                    d_x.append(x4)
        else:
            nis_acc = {}
        tracker.prune(rel)
        alive = set()
        for tid, x4, P4 in tracker.tracks(tk):
            alive.add(tid)
            if tid not in slot_of:
                free = [q for q in range(max_tracks) if q not in slot_of.values()]
                if not free:
                    continue
                slot_of[tid] = free[0]
            q = slot_of[tid]
            ids[k, q], X[k, q], P_out[k, q] = tid, x4, P4
            if tid in nis_acc:
                v = nis_acc[tid]
                NIS[k, q] = float(np.mean([a for a, _ in v]))
                DOF[k, q] = float(v[0][1])
        for tid in [i for i in slot_of if i not in alive]:
            del slot_of[tid]
    diag = {"t": np.array(d_t), "sensor": np.array(d_s, int), "tid": np.array(d_id, int), "nis": np.array(d_nis),
            "dof": np.array(d_dof), "nu": np.array(d_nu).reshape(-1, 3), "sd": np.array(d_sd).reshape(-1, 3),
            "x": np.array(d_x).reshape(-1, 4)}
    return {"ids": ids, "x": X, "P": P_out, "nis": NIS, "nis_dof": DOF}, diag
