"""Sensor fusion family: night, rain, three sensors, one hidden fault.

The ego car drives 36 s on a 3-lane straight road at about 11 m/s (40 km/h, night and rain). Around it:

* ``id 1`` (lead truck, lane 1) leaves the lane to the right at about 16 s,
* ``id 2`` (cut-in car) merges from the left lane into the ego lane at about 10 s,
* ``id 3`` (hidden car) drives slowly in the ego lane *behind the truck and the
  cut-in car* and is occluded (LiDAR and camera blind, radar only sometimes) until the
  ego changes lane and sees past them,
* ``id 4`` and ``id 5`` are background traffic, ``id 6`` is a fast car that overtakes the ego car
  at 14-17 s (relative speed 7.5 m/s).

One sensor (picked by the seed) has a hidden fault that starts after 8-12 s:
a position **bias**, **stale timestamps** (latency of 0.40-0.50 s: the data describe the scene that long ago but carry the current stamp) or intermittent **dropout**.
"""
from __future__ import annotations

import math

import numpy as np

from ..geometry import wrap_angle
from ..rng import make_rng
from ..road import straight_road
from ..sensors import CAMERA, LIDAR, RADAR, SENSOR_INFO, SENSOR_NAMES, nominal_noise, occlusion_fraction
from ..world import Scenario, actor_dict, frenet_script, register

FAULT_TYPES = ("bias", "latency", "dropout")


@register("fusion_night")
class FusionNight(Scenario):
    """Multi-sensor measurement stream with hidden truth.

    Args:
        seed: Integer seed.
        duration: Run length (s). Default 36.
        rain: Rain intensity, 1.0 is the lab difficulty (0 = dry, for debugging).
        fault: ``None`` (chosen by the seed), ``False`` (no fault) or a dict
            ``{'sensor': 'radar', 'type': 'bias'}`` (Coach/debug only).
    """

    def __init__(self, seed: int, duration: float = 36.0, rain: float = 1.0, fault=None, **kw):
        super().__init__(seed, duration=duration, rain=rain, fault=fault, **kw)
        self.rain = float(rain)
        self.n = int(round(duration / self.dt))
        self.road = straight_road(length=900.0, lanes=3)
        self._build_actors()
        self._build_fault(fault)
        self._meas = None
        self._truth = None

    # ------------------------------------------------------------------ actors
    def _build_actors(self):
        r = make_rng(self.seed, "layout")
        u = r.uniform
        road, n, dt = self.road, self.n, self.dt
        L = road.lane_d
        t_cut = u(9.0, 10.5)
        t_exit = u(15.0, 17.5)
        t_ego = u(21.0, 23.0)
        self.ego_script = frenet_script(road, n, dt, id=0, role="ego", s0=0.0, d0=L(1), v0=11.0,
                                        lane_events=[(t_ego, 4.0, L(2))])
        # small deterministic weave on top of the lane change (makes ego motion non-trivial)
        t = np.arange(n) * dt
        weave = 0.35 * np.sin(2 * math.pi * t / 9.0 + u(0, 6.28))
        d = self.ego_script.d + weave
        x, y, rp = road.to_xy(self.ego_script.s, d)
        yaw = rp + np.arctan2(np.gradient(d, dt), np.maximum(self.ego_script.v, 5.0))
        self.ego_script.x, self.ego_script.y, self.ego_script.yaw, self.ego_script.d = x, y, yaw, d
        self.ego_script.v = np.hypot(np.gradient(x, dt), np.gradient(y, dt))
        truck = frenet_script(road, n, dt, id=1, role="lead", s0=u(43, 46), d0=L(1), v0=10.4,
                              lane_events=[(t_exit, 4.0, L(0))], size=(9.0, 2.5, 3.2))
        cut = frenet_script(road, n, dt, id=2, role="target", s0=u(8, 12), d0=L(2), v0=12.0,
                            speed_events=[(t_cut + 3.0, 10.0, 1.0)], lane_events=[(t_cut, 3.0, L(1))])
        hidden = frenet_script(road, n, dt, id=3, role="traffic", s0=u(70, 74), d0=L(1), v0=10.0,
                               size=(4.4, 1.9, 1.5))
        bg1 = frenet_script(road, n, dt, id=4, role="traffic", s0=u(12, 18), d0=L(0), v0=15.4, size=(4.4, 1.9, 1.5))
        bg2 = frenet_script(road, n, dt, id=5, role="traffic", s0=u(55, 62), d0=L(2), v0=13.5, size=(4.8, 1.9, 1.5))
        # fast overtaking car (id 6, lane 0): passes the ego car at 14-17 s and pulls away at +7.5 m/s,
        # so a stale time stamp shows up clearly as an innovation proportional to relative speed
        t_pass = u(14.0, 17.0)
        fast = frenet_script(road, n, dt, id=6, role="traffic", s0=-7.5 * t_pass, d0=L(0), v0=18.5, size=(4.4, 1.9, 1.5))
        self.actors = [truck, cut, hidden, bg1, bg2, fast]
        self.events = [
            {"t": round(t_cut, 2), "label": "Cut-in starts"},
            {"t": round(t_exit, 2), "label": "Truck leaves the lane"},
            {"t": round(t_ego, 2), "label": "Ego changes lane, hidden car comes into view"},
        ]
        self.t_cut, self.t_exit = t_cut, t_exit

    # ------------------------------------------------------------------ fault
    def _build_fault(self, fault):
        r = make_rng(self.seed, "fault")
        if fault is False:
            self.fault = None
            return
        sensor = r.choice(SENSOR_NAMES)
        ftype = r.choice(FAULT_TYPES)
        onset = r.uniform(8.0, 12.0)
        if isinstance(fault, dict):
            sensor = fault.get("sensor", sensor)
            ftype = fault.get("type", ftype)
            onset = fault.get("onset", onset)
        p = {}
        sgn = 1.0 if r.random() < 0.5 else -1.0
        if ftype == "bias":
            p = {"lidar": {"dx": 1.6, "dy": 1.0 * sgn}, "radar": {"d_bearing": 0.07 * sgn, "d_range": 0.8},
                 "camera": {"d_bearing": 0.08 * sgn, "range_scale": 1.12}}[sensor]
        elif ftype == "latency":
            p = {"extra_latency_s": {"lidar": 0.45, "radar": 0.40, "camera": 0.50}[sensor]}
        else:
            starts = [onset + 0.0, onset + 7.0, onset + 14.0]
            p = {"windows": [[round(s, 2), round(s + r.uniform(2.2, 3.0), 2)] for s in starts]}
        self.fault = {"sensor": sensor, "type": ftype, "onset": round(onset, 2), "params": p}

    # ------------------------------------------------------------------ truth
    def _ego_arr(self):
        e = self.ego_script
        t = np.arange(self.n) * self.dt
        yr = np.gradient(np.unwrap(e.yaw), self.dt)
        return np.stack([t, e.x, e.y, e.yaw, e.v, yr], axis=1)

    def ground_truth(self) -> dict:
        """Hidden truth (for the Coach and reference solutions only).

        Returns:
            dict with ``t (N,)``, ``ids (A,)``, ``roles``, ``dims (A,3)`` (length, width,
            height), ``pos (N,A,2)``, ``vel (N,A,2)``, ``yaw (N,A)``, ``occluded (N,A)`` (0..1,
            fraction of the actor hidden from the ego), ``scorable (N,A)`` (bool, actor inside the
            region where a tracker is expected to work: 5-70 m ahead and within 20 m laterally),
            ``ego (N,6)``, ``meas_actor (M,)`` (which actor produced each measurement row, -1 =
            clutter), ``fault`` (dict or None) and ``events``.
        """
        if self._truth is not None:
            return self._truth
        self.measurements()
        return self._truth

    def _truth_arrays(self):
        n, dt = self.n, self.dt
        A = len(self.actors)
        pos = np.stack([np.stack([a.x, a.y], axis=1) for a in self.actors], axis=1)
        vel = np.gradient(pos, dt, axis=0)
        yaw = np.stack([a.yaw for a in self.actors], axis=1)
        ego = self._ego_arr()
        occ = np.zeros((n, A))
        for k in range(n):
            ex, ey = ego[k, 1], ego[k, 2]
            boxes = [(self.actors[j].x[k], self.actors[j].y[k], self.actors[j].yaw[k], self.actors[j].length, self.actors[j].width)
                     for j in range(A)]
            for j in range(A):
                if math.hypot(boxes[j][0] - ex, boxes[j][1] - ey) > 120:
                    continue
                occ[k, j] = occlusion_fraction(ex, ey, boxes[j], [b for q, b in enumerate(boxes) if q != j])
        c, s = np.cos(ego[:, 3]), np.sin(ego[:, 3])
        dx, dy = pos[:, :, 0] - ego[:, None, 1], pos[:, :, 1] - ego[:, None, 2]
        lx, ly = c[:, None] * dx + s[:, None] * dy, -s[:, None] * dx + c[:, None] * dy
        scorable = (lx > 5) & (lx < 70) & (np.abs(ly) < 20)
        return pos, vel, yaw, ego, occ, scorable

    # ------------------------------------------------------------------ measurements
    def measurements(self) -> dict:
        """The full time-stamped measurement stream the student sees (no ground truth).

        The same ``(seed)`` gives the same stream on every machine, and the Coach
        regenerates it (plus the truth) from the seed alone.

        Returns:
            dict with

            * ``dt`` (s), ``n_steps``, ``duration``, ``sensors`` (rates, latency, fields),
              ``noise`` (datasheet 1-sigma, only a starting point), ``weather``;
            * ``ego (N, 6)``: odometry ``[t, x, y, yaw, v, yaw_rate]`` per 20 Hz step
              (noise-free, the ego pose is assumed known);
            * ``t (M,)``: time stamp of each measurement (when it was taken);
            * ``t_arrive (M,)``: when it reaches the tracker (stamp + latency); rows are
              sorted by ``t_arrive``, so a slow sensor arrives *out of order* in ``t``;
            * ``sensor (M,)``: 0 lidar, 1 radar, 2 camera;
            * ``z (M, 3)``: lidar ``[x, y, nan]`` in the ego frame; radar
              ``[range, bearing, range_rate]``; camera ``[range, bearing, nan]``;
            * ``ego_pose (M, 3)``: ``[x, y, yaw]`` of the ego at the stamp ``t``.
        """
        if self._meas is not None:
            return self._meas
        pos, vel, yaw, ego, occ, scorable = self._truth_arrays()
        n, dt, A = self.n, self.dt, len(self.actors)
        rain = self.rain
        rows = []  # (t_stamp, t_arrive, sensor, z0, z1, z2, actor, order)
        info = SENSOR_INFO
        f = self.fault
        cam_bias = {a.id: make_rng(self.seed, "camsize", a.id).normal(0.03) for a in self.actors}

        def in_window(t, w):
            return any(a <= t < b for a, b in w)

        for k in range(n):
            t = k * dt
            for sname, code in (("lidar", LIDAR), ("radar", RADAR), ("camera", CAMERA)):
                if code == LIDAR and k % 2 != 0:
                    continue
                if code == CAMERA and k % 2 != 1:
                    continue
                faulty = f is not None and f["sensor"] == sname and t >= f["onset"]
                kk = k
                if faulty and f["type"] == "latency":
                    kk = max(0, k - int(round(f["params"]["extra_latency_s"] / dt)))
                if faulty and f["type"] == "dropout" and in_window(t, f["params"]["windows"]):
                    continue
                rng = make_rng(self.seed, "meas", sname, k)
                ex, ey, eyaw, ev = ego[kk, 1], ego[kk, 2], ego[kk, 3], ego[kk, 4]
                c, s = math.cos(eyaw), math.sin(eyaw)
                for j in range(A):
                    dx, dy = pos[kk, j, 0] - ex, pos[kk, j, 1] - ey
                    lx, ly = c * dx + s * dy, -s * dx + c * dy
                    r = math.hypot(lx, ly)
                    brg = math.atan2(ly, lx)
                    o = occ[kk, j]
                    u1, g1, g2, g3 = rng.random(), rng.normal(), rng.normal(), rng.normal()
                    row = None
                    if code == LIDAR:
                        if r < 70 and abs(brg) < math.pi / 2 and o < 0.5:
                            p = float(np.clip(0.98 - 0.0025 * r * (1 + 0.8 * rain), 0.35, 0.98))
                            if u1 < p:
                                sg = (0.08 + 0.004 * r) * (1 + 0.5 * rain)
                                row = (lx + g1 * sg, ly + g2 * sg, math.nan)
                    elif code == RADAR:
                        if r < 120 and abs(brg) < math.radians(35):
                            p, k2 = (0.5, 2.0) if o >= 0.5 else (0.95, 1.0)
                            if u1 < p:
                                rvx = vel[kk, j, 0] - ev * math.cos(eyaw)
                                rvy = vel[kk, j, 1] - ev * math.sin(eyaw)
                                rr = (rvx * dx + rvy * dy) / max(r, 1e-3)
                                row = (r + g1 * k2 * (0.25 + 0.004 * r), brg + g2 * k2 * 0.025 * (1 + 0.1 * rain),
                                       rr + g3 * k2 * 0.12)
                    else:
                        if r < 60 and abs(brg) < math.radians(50) and o < 0.3:
                            p = float(np.clip(0.92 - 0.008 * max(r - 15.0, 0.0) * (1 + 0.5 * rain), 0.3, 0.95))
                            if u1 < p:
                                rel = (0.06 + 0.0015 * r) * (1 + 0.3 * rain)
                                row = (r * (1 + cam_bias[self.actors[j].id] + g1 * rel), brg + g2 * 0.008, math.nan)
                    if row is None:
                        continue
                    if faulty and f["type"] == "bias":
                        p_ = f["params"]
                        if code == LIDAR:
                            row = (row[0] + p_["dx"], row[1] + p_["dy"], row[2])
                        elif code == RADAR:
                            row = (row[0] + p_["d_range"], row[1] + p_["d_bearing"], row[2])
                        else:
                            row = (row[0] * p_["range_scale"], row[1] + p_["d_bearing"], row[2])
                    rows.append((t, t + info[sname]["latency_s"], code, row[0], row[1], row[2], self.actors[j].id))
                # clutter
                if code == LIDAR:
                    for _ in range(rng.poisson(0.35 * (0.5 + rain))):
                        rows.append((t, t + info[sname]["latency_s"], code, rng.uniform(5, 60), rng.uniform(-12, 12), math.nan, -1))
                elif code == RADAR:
                    for _ in range(rng.poisson(0.45)):
                        b = rng.uniform(-0.5, 0.5)
                        rows.append((t, t + info[sname]["latency_s"], code, rng.uniform(8, 100), b, -ev * math.cos(b) + rng.normal(0.15), -1))
                else:
                    for _ in range(rng.poisson(0.35 * (0.5 + rain))):
                        rows.append((t, t + info[sname]["latency_s"], code, rng.uniform(10, 50), rng.uniform(-0.7, 0.7), math.nan, -1))
        rows.sort(key=lambda r_: (round(r_[1], 6), r_[2]))
        arr = np.array([(r_[0], r_[1], r_[2], r_[3], r_[4], r_[5], r_[6]) for r_ in rows], float).reshape(-1, 7)
        idx = np.clip(np.rint(arr[:, 0] / dt).astype(int), 0, n - 1)
        # a stale (latency-fault) row keeps its nominal stamp, so ego_pose is the pose at the stamp
        self._meas = {
            "dt": dt, "n_steps": n, "duration": n * dt, "sensors": SENSOR_INFO, "noise": nominal_noise(),
            "weather": {"night": True, "rain": rain},
            "ego": ego,
            "t": arr[:, 0], "t_arrive": arr[:, 1], "sensor": arr[:, 2].astype(np.int8), "z": arr[:, 3:6],
            "ego_pose": ego[idx][:, 1:4],
        }
        self._truth = {
            "t": ego[:, 0], "ids": np.array([a.id for a in self.actors]), "roles": [a.role for a in self.actors],
            "dims": np.array([[a.length, a.width, a.height] for a in self.actors]),
            "pos": pos, "vel": vel, "yaw": yaw, "occluded": occ, "scorable": scorable, "ego": ego,
            "meas_actor": arr[:, 6].astype(int), "fault": self.fault, "events": self.events,
        }
        return self._meas

    # ------------------------------------------------------------------ frames for logs
    def frame_actors(self, k: int):
        """Truth actors of step ``k`` in log-schema form (ego excluded)."""
        return [actor_dict(a, k) for a in self.actors]

    def ego_frame(self, k: int) -> dict:
        """Ego record of step ``k`` in log-schema form."""
        e = self._ego_arr()[k]
        return {"x": round(float(e[1]), 3), "y": round(float(e[2]), 3), "yaw": round(float(e[3]), 4), "v": round(float(e[4]), 3),
                "steer": 0.0, "accel": 0.0}
