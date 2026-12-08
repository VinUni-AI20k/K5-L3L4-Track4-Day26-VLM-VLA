"""Motion planning and control family: a highway course with a cut-in, a bend and a stopped truck.

A 3-lane highway (lane 0 is the right-most). The ego starts in lane 1 at 20 m/s
and must reach ``goal_s`` (1000 m) within 80 s without a collision or leaving
the road. Scripted traffic never reacts to the ego car:

* ``id 1`` cut-in car: appears ahead in the left lane, merges into the ego lane
  at about 6 s, slows to 17.5 m/s and moves back to the left lane before the truck.
* ``id 2`` stopped truck blocking the ego lane at about 700 m (after the bend).
* ``id 3`` fast car in the left lane that passes the ego early.
* ``id 4`` second fast car in the left lane that overtakes a 22 m/s ego a few
  seconds before the truck: an early lane change to the left is unsafe. The right
  lane is always free after the cut-in, so the course is feasible.

The agent sees noisy detections (position, velocity, size, stable ids) and the
road. Observations, actions and ``info`` are documented in ``docs/python-api.md``.
"""
from __future__ import annotations

import math

import numpy as np

from ..geometry import rect_corners, rect_distance, rects_overlap, wrap_angle
from ..rng import make_rng
from ..road import curved_highway
from ..vehicle import CAR, step_bicycle
from ..world import Scenario, actor_dict, frenet_script, register

CAR_SIZE = (4.6, 1.9, 1.5)
TRUCK_SIZE = (12.0, 2.5, 3.6)


@register("drive_course")
class DriveCourse(Scenario):
    """Gym-style driving environment.

    Args:
        seed: Integer seed.
        goal_s: Arclength of the finish line (m).
        t_max: Time limit (s).
        traffic: ``False`` removes all traffic (pure lane keeping, for the early tasks).
        perception_noise: Scale of the perception noise (1.0 = lab difficulty).
    """

    action_names = ("steer_rad", "accel_mps2")

    def __init__(self, seed: int, goal_s: float = 1000.0, t_max: float = 80.0, traffic: bool = True,
                 perception_noise: float = 1.0, **kw):
        super().__init__(seed, goal_s=goal_s, t_max=t_max, traffic=traffic, perception_noise=perception_noise, **kw)
        self.goal_s, self.t_max, self.traffic, self.pn = float(goal_s), float(t_max), bool(traffic), float(perception_noise)
        self.road = curved_highway(length=1400.0, lanes=3)
        self.n_max = int(round(self.t_max / self.dt)) + 2
        self._layout()
        self._reset_state()

    # ------------------------------------------------------------------ layout
    def _layout(self):
        r = make_rng(self.seed, "layout")
        u = r.uniform
        road, n, dt = self.road, self.n_max, self.dt
        L = road.lane_d
        self.actors = []
        self.events = []
        if not self.traffic:
            return
        t_cut = u(5.5, 7.0)
        s_truck = u(690.0, 715.0)
        t_arr = s_truck / 22.0
        cut_speed = [(t_cut + 2.0, 17.5, 1.8)]
        s_a0 = u(27.0, 33.0)
        mk = lambda lane_events: frenet_script(road, n, dt, id=1, role="target", s0=s_a0, d0=L(2), v0=19.5,
                                               speed_events=cut_speed, lane_events=lane_events, size=CAR_SIZE)
        probe = mk([(t_cut, 2.8, L(1))])
        k_leave = int(np.argmax(probe.s >= s_truck - 120.0))
        t_leave = k_leave * dt
        # cut-in car merges into the ego lane, slows to 17.5 m/s, then moves over to the left lane before the truck
        self.actors.append(mk([(t_cut, 2.8, L(1)), (t_leave, 3.0, L(2))]))
        self.actors.append(frenet_script(road, n, dt, id=2, role="truck", s0=s_truck, d0=L(1), v0=0.0, size=TRUCK_SIZE))
        self.actors.append(frenet_script(road, n, dt, id=3, role="traffic", s0=u(-70, -55), d0=L(2), v0=28.5, size=CAR_SIZE))
        # second overtaking car: passes a 22 m/s ego about 6 s before it reaches the truck
        t_pass = t_arr - u(5.0, 8.0)
        self.actors.append(frenet_script(road, n, dt, id=4, role="traffic", s0=22.0 * t_pass - 29.0 * t_pass, d0=L(2), v0=29.0, size=CAR_SIZE))
        self.events = [{"t": round(t_cut, 2), "label": "Cut-in starts"},
                       {"t": round(t_pass, 2), "label": "Fast car overtakes on the left"},
                       {"t": round(t_leave, 2), "label": "Cut-in car moves to the left lane"}]
        self.s_truck, self.t_cut = s_truck, t_cut

    def _reset_state(self):
        r = self.road
        x, y, yaw = r.to_xy(0.0, r.lane_d(1))
        self.state = np.array([float(x), float(y), float(yaw), 20.0, 0.0, 0.0])
        self.k = 0
        self.hist = [self.state.copy()]
        self.done = False
        self.collided = False
        self.collided_with = None
        self.off_road = False
        self.reached = False
        self.gap_min = 1e9
        self.reason = None
        self._hint = 0.0
        self._cte_hist = []
        self._gap_hist = []
        self._obs_cache = None

    # ------------------------------------------------------------------ gym API
    def reset(self, seed=None):
        """Start a new episode.

        Args:
            seed: Optional new seed. If it differs from the current one the
                traffic layout is regenerated; ``None`` keeps the current seed.

        Returns:
            The first observation (see :meth:`observe`).
        """
        if seed is not None and int(seed) != self.seed:
            self.seed = int(seed)
            self.params["seed"] = self.seed
            self._layout()
        self._reset_state()
        return self.observe()

    def step(self, action):
        """Advance one 20 Hz step.

        Args:
            action: ``(steer_rad, accel_mps2)``. Steering is the front-wheel angle
                (rate-limited to 1.2 rad/s, +-0.55 rad), acceleration is clipped to
                [-7, 3] m/s^2.

        Returns:
            ``(obs, done, info)``. ``info`` has ``collision``, ``collided_with``,
            ``off_road``, ``goal``, ``timeout``, ``cte`` (m, to the nearest lane centre),
            ``gap`` (m, closest bumper distance to any actor right now), ``gap_min`` (so far),
            ``t`` and ``s``.
        """
        if self.done:
            return self._last_obs, True, self._info()
        steer, accel = float(action[0]), float(action[1])
        if not (math.isfinite(steer) and math.isfinite(accel)):
            steer, accel = 0.0, -3.0
        self.state = step_bicycle(self.state, steer, accel, self.dt)
        self.k += 1
        self.hist.append(self.state.copy())
        t = self.k * self.dt
        s, d, ryaw = self.road.project(self.state[0], self.state[1], self._hint)
        self._hint = s
        ego = rect_corners(self.state[0], self.state[1], self.state[2], CAR["length"], CAR["width"])
        gap = 1e9
        for a in self.actors:
            ax, ay, ayaw, _ = a.pose(self.k)
            if abs(ax - self.state[0]) > 40 or abs(ay - self.state[1]) > 40:
                continue
            dist = rect_distance(ego, rect_corners(ax, ay, ayaw, a.length, a.width))
            gap = min(gap, dist)
            if dist <= 0.0 and not self.collided:
                self.collided, self.collided_with = True, a.id
        self.gap_min = min(self.gap_min, gap)
        self._gap_now = gap
        self._cte_hist.append(d - float(self.road.lane_d(self.road.lane_index(d))))
        self._gap_hist.append(gap if gap < 1e8 else float("nan"))
        if abs(d) > self.road.half_width + 0.5 and not self.off_road:
            self.off_road = True
        if s >= self.goal_s:
            self.reached, self.done, self.reason = True, True, "goal"
        if self.collided:
            self.done, self.reason = True, "collision"
        elif self.off_road:
            self.done, self.reason = True, "off_road"
        elif t >= self.t_max - 1e-9 and not self.reached:
            self.done, self.reason = True, "timeout"
        obs = self.observe()
        self._last_obs = obs
        return obs, self.done, self._info()

    def _info(self) -> dict:
        s, d, _ = self.road.project(self.state[0], self.state[1], self._hint)
        return {"collision": self.collided, "collided_with": self.collided_with, "off_road": self.off_road,
                "goal": self.reached, "timeout": self.reason == "timeout", "reason": self.reason,
                "cte": float(d - self.road.lane_d(self.road.lane_index(d))), "gap": float(getattr(self, "_gap_now", 1e9)),
                "gap_min": float(self.gap_min), "t": self.k * self.dt, "s": float(s)}

    # ------------------------------------------------------------------ observation
    def observe(self) -> dict:
        """Build the observation for the current step.

        Returns:
            dict with ``t`` (s), ``step`` (int), ``ego`` ``[x, y, yaw, v, steer, accel]`` (exact),
            ``frenet`` ``[s, d, d_psi]`` (arclength, offset left of the centre line, heading minus
            road heading), ``lane`` (``index``, ``n_lanes``, ``width``, ``d_centers``),
            ``centerline (50, 4)`` ``[x, y, yaw, curvature]`` every 2 m from the ego's ``s``,
            ``actors (K, 7)`` perceived ``[id, x, y, vx, vy, length, width]`` (noisy, may miss
            an actor for a step, sorted by distance, 120 m ahead / 60 m behind) and ``goal_s``.
        """
        st = self.state
        s, d, ryaw = self.road.project(st[0], st[1], self._hint)
        t = self.k * self.dt
        rng = make_rng(self.seed, "perception", self.k)
        rows = []
        c, sn = math.cos(st[2]), math.sin(st[2])
        for a in self.actors:
            ax, ay, ayaw, av = a.pose(self.k)
            dx, dy = ax - st[0], ay - st[1]
            lon = c * dx + sn * dy
            u1, g = rng.random(), rng.normal(size=6)
            if lon > 120 or lon < -60 or abs(dy * c - dx * sn) > 30:
                continue
            if u1 < 0.03:  # missed detection
                continue
            r_ = math.hypot(dx, dy)
            sp = (0.25 + 0.003 * r_) * self.pn
            sv = 0.25 * self.pn
            rows.append((r_, [a.id, ax + g[0] * sp, ay + g[1] * sp, av * math.cos(ayaw) + g[2] * sv,
                              av * math.sin(ayaw) + g[3] * sv, a.length + 0.1 * g[4] * self.pn, a.width + 0.05 * g[5] * self.pn]))
        rows.sort(key=lambda q: q[0])
        actors = np.array([q[1] for q in rows], float).reshape(-1, 7)
        lane = {"index": int(self.road.lane_index(d)), "n_lanes": self.road.lanes, "width": self.road.lane_width,
                "d_centers": np.asarray(self.road.lane_d(np.arange(self.road.lanes)), float)}
        obs = {"t": t, "step": self.k, "ego": st.copy(), "frenet": np.array([s, d, wrap_angle(st[2] - ryaw)]),
               "lane": lane, "centerline": self.road.lookahead(s, 50, 2.0), "actors": actors, "goal_s": self.goal_s}
        self._last_obs = obs
        return obs

    # ------------------------------------------------------------------ outputs
    def trajectory(self) -> np.ndarray:
        """Ego states so far, array ``(n + 1, 6)`` ``[x, y, yaw, v, steer, accel]``."""
        return np.array(self.hist)

    def actor_truth(self, k: int):
        """Truth actors at step ``k`` in log-schema form."""
        return [actor_dict(a, k) for a in self.actors]
