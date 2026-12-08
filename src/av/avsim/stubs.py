"""Lab interface: the functions a student fills in (same names and signatures as ``avsim.reference``).

Student repositories ship this file instead of ``avsim/reference``. The Coach swaps in the reference
by importing from ``avsim.reference`` (``from avsim.reference import INTERFACE``). Every function here
raises ``NotImplementedError`` until it is implemented; ``docs/python-api.md`` documents shapes and
units.

Sensor fusion and motion prediction: ``Tracker``, ``associate``, ``nis_statistic``,
``nis_consistency``, ``predict_cv``, ``predict_ctrv``, ``estimate_turn_rate``, ``predict_multimodal``,
``diagnose``.

Kinematics, planning and control: ``astar``, ``hybrid_astar``, ``quintic_lane_change``,
``pid_step``, ``pure_pursuit``, ``stanley``, ``mpc_step``, ``Controller``.
"""
from __future__ import annotations

import numpy as np

__all__ = ["Tracker", "associate", "nis_statistic", "nis_consistency", "predict_cv", "predict_ctrv",
           "estimate_turn_rate", "predict_multimodal", "diagnose", "astar", "hybrid_astar", "quintic_lane_change",
           "pid_step", "pure_pursuit", "stanley", "mpc_step", "Controller"]

_T = np.arange(1, 13) * 0.5  # prediction times: 0.5 s .. 6 s


def _todo(name):
    raise NotImplementedError(f"{name}: not implemented yet (see docs/python-api.md)")


# ----------------------------------------------------------------------------- sensor fusion
class Tracker:
    """Multi-sensor tracker used by ``avsim.run_tracker``.

    State of a track: ``[x, y, vx, vy]`` in the world frame.

    Args:
        noise: Dict ``sensor_name -> f(range) -> 1-sigma array`` or ``None`` for your own defaults.
        sigma_a: Process noise of the white-acceleration model (m/s^2).
        gate_prob: Gating probability (``None`` = no gating).
        confirm_hits: Hits needed to confirm a track.
        max_coast: Seconds a confirmed track may coast without updates.
        **options: Any extra options you add.
    """

    def __init__(self, noise=None, sigma_a: float = 1.0, gate_prob: float | None = 0.99, confirm_hits: int = 4,
                 max_coast: float = 1.5, **options):
        self.noise, self.sigma_a, self.gate_prob = noise, sigma_a, gate_prob
        self.confirm_hits, self.max_coast, self.options = confirm_hits, max_coast, options

    def predict(self, t: float) -> None:
        """Advance every track to time ``t`` (state transition and process noise)."""
        _todo("Tracker.predict")

    def update(self, sensor: int, t: float, z, ego) -> list:
        """Associate one scan (gating + Hungarian), update matched tracks, start new ones.

        Args:
            sensor: 0 lidar, 1 radar, 2 camera.
            t: Time of the scan (``predict(t)`` has been called).
            z: ``(M, 3)`` measurements (unused columns NaN).
            ego: ``(x, y, yaw, vx, vy)`` of the ego car at time ``t``.

        Returns:
            List of ``(track_id, nis, dof, nu, sd, x4)`` for every associated pair: normalised innovation
            squared, its degrees of freedom, raw innovation ``(dof,)``, predicted innovation standard
            deviations ``(dof,)`` and the track state before the update.
        """
        _todo("Tracker.update")

    def prune(self, t: float) -> None:
        """Delete stale tracks (called once per step)."""
        _todo("Tracker.prune")

    def tracks(self, t: float):
        """Confirmed tracks predicted to time ``t``: list of ``(track_id, x4 (4,), P4 (4, 4))``."""
        _todo("Tracker.tracks")


def associate(cost, gate: float):
    """Optimal assignment with gating.

    Args:
        cost: ``(n_tracks, n_meas)`` squared Mahalanobis distances (``inf`` = impossible).
        gate: Maximum accepted cost.

    Returns:
        ``(pairs, unmatched_tracks, unmatched_meas)``; ``pairs`` is a list of ``(track, meas)`` indices.
    """
    _todo("associate")


def nis_statistic(innov, S) -> float:
    """Normalised innovation squared ``v^T S^-1 v`` of one innovation ``(m,)`` with covariance ``(m, m)``."""
    _todo("nis_statistic")


def nis_consistency(values, dof: int, alpha: float = 0.05) -> dict:
    """Is a series of NIS values consistent with chi-square(``dof``)?

    Returns:
        dict with at least ``mean``, ``lo``, ``hi``, ``consistent`` and ``frac_inside``.
    """
    _todo("nis_consistency")


def predict_cv(x4, times=_T):
    """Constant-velocity prediction of ``[x, y, vx, vy]`` at ``times`` (s): array ``(H, 2)``."""
    _todo("predict_cv")


def predict_ctrv(x4, omega: float, tau: float = 3.0, times=_T):
    """Constant turn rate and velocity prediction (turn rate relaxes with time constant ``tau``): ``(H, 2)``."""
    _todo("predict_ctrv")


def estimate_turn_rate(vel_history, dt: float, window: float = 1.0) -> float:
    """Turn rate (rad/s) from a history of ``[vx, vy]`` samples spaced ``dt`` seconds."""
    _todo("estimate_turn_rate")


def predict_multimodal(x4, road, omega: float = 0.0, times=_T):
    """Several futures for a car on a multi-lane road.

    Returns:
        ``(modes (M, H, 2), prob (M,))`` with probabilities summing to 1.
    """
    _todo("predict_multimodal")


def diagnose(meas: dict, diag: dict) -> dict:
    """Find the faulty sensor and its type from innovation statistics.

    Args:
        meas: ``Scenario.measurements()``.
        diag: Diagnostics of a tracker run (see ``avsim.run_tracker``).

    Returns:
        ``{'sensor': 'lidar'|'radar'|'camera'|None, 'type': 'bias'|'latency'|'dropout'|None, ...}``.
    """
    _todo("diagnose")


# ----------------------------------------------------------------------------- planning and control
def astar(blocked, start, goal):
    """A* between two ``(row, col)`` cells of a boolean occupancy grid (``True`` = blocked).

    Returns:
        List of ``(row, col)`` from start to goal, or ``None`` if unreachable.
    """
    _todo("astar")


def hybrid_astar(env, step: float = 1.2, n_yaw: int = 36, xy_res: float = 0.5, max_expansions: int = 60000):
    """Hybrid A* for a ``parking_aa`` scenario.

    Returns:
        ``(n, 3)`` array ``[x, y, yaw]`` from ``env.start`` to ``env.goal``, or ``None``.
    """
    _todo("hybrid_astar")


def quintic_lane_change(road, s0: float, d0: float, d_dot0: float, d1: float, v: float, T: float, dt: float = 0.1):
    """Lateral quintic ``d(t)`` from ``d0`` to ``d1`` in ``T`` seconds at constant speed ``v``.

    Returns:
        dict with ``t``, ``s``, ``d``, ``xy (n, 2)`` and ``jerk_cost``.
    """
    _todo("quintic_lane_change")


def pid_step(state, err: float, dt: float, kp: float, ki: float = 0.0, kd: float = 0.0,
             limit: float = float("inf"), i_limit: float = float("inf")):
    """One PID step without hidden state: ``state = (integral, previous_error)`` (start ``(0.0, None)``).

    Returns:
        ``(u, new_state)``.
    """
    _todo("pid_step")


def pure_pursuit(pose, target, wheelbase: float = 2.8) -> float:
    """Steering angle (rad) that drives a bicycle at ``pose = (x, y, yaw)`` onto the point ``target = (x, y)``."""
    _todo("pure_pursuit")


def stanley(pose, v: float, path_xy, path_yaw, k: float = 1.2, k_soft: float = 1.0) -> float:
    """Stanley steering angle (rad): heading error plus ``atan(k e / (v + k_soft))``."""
    _todo("stanley")


def mpc_step(e_y: float, e_psi: float, v, kappa, steer_prev: float = 0.0, ref=0.0, horizon: int = 15, dt: float = 0.1,
             q_y: float = 2.0, q_psi: float = 0.5, r: float = 0.5, r_rate: float = 2.0, wheelbase: float = 2.8,
             max_steer: float = 0.55, max_rate: float = 1.2, iters: int = 60, warm=None):
    """Lateral MPC step on the error model ``e_y += v dt e_psi``, ``e_psi += (v dt / L) u - v kappa dt``.

    Minimise ``sum q_y (e_y - ref)^2 + q_psi e_psi^2 + r (u - atan(L kappa))^2 + r_rate (u[k] - u[k-1])^2`` over the
    horizon subject to ``|u| <= max_steer`` and ``|u[k] - u[k-1]| <= max_rate dt`` (``u[-1] = steer_prev``).

    Returns:
        ``(steer, info)`` with ``info = {"u": (N,), "e_y": (N+1,), "e_psi": (N+1,), "cost": float}``.
    """
    _todo("mpc_step")


class Controller:
    """Driver for ``drive_course``: ``Controller(road)(obs) -> (steer_rad, accel_mps2)``.

    Args:
        road: ``avsim.road.Road`` of the course.
        v_set: Cruise speed (m/s).
        t_lc: Lane-change duration (s).
    """

    def __init__(self, road, v_set: float = 23.0, t_lc: float = 4.5):
        self.road, self.v_set, self.t_lc = road, v_set, t_lc

    def __call__(self, obs):
        """Return ``(steer_rad, accel_mps2)`` for the observation ``obs`` (see ``DriveCourse.observe``)."""
        _todo("Controller.__call__")
