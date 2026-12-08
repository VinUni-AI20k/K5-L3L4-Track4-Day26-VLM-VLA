"""Scripted traffic and the scenario registry.

Traffic never reacts to the ego car (collisions are only *checked*), so a run
is a pure function of ``(scenario, seed, params, ego actions)`` and replaying
the same actions reproduces it exactly.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np

__all__ = ["ActorScript", "frenet_script", "Scenario", "register", "smooth5"]


def smooth5(u):
    """Quintic smooth-step: 0 -> 1 with zero velocity and acceleration at both ends."""
    u = np.clip(u, 0.0, 1.0)
    return u ** 3 * (10 - 15 * u + 6 * u * u)


@dataclass
class ActorScript:
    """Pre-computed trajectory of one scripted actor on the 20 Hz grid.

    Attributes:
        id: Stable integer id.
        role: ``'ego'``, ``'lead'``, ``'target'``, ``'traffic'``, ``'truck'`` or ``'obstacle'``.
        x, y, yaw, v: Arrays of length ``N`` (world frame, m, rad, m/s).
        length, width, height: Footprint (m).
    """

    id: int
    role: str
    x: np.ndarray
    y: np.ndarray
    yaw: np.ndarray
    v: np.ndarray
    length: float = 4.6
    width: float = 1.9
    height: float = 1.5
    s: np.ndarray = field(default=None, repr=False)
    d: np.ndarray = field(default=None, repr=False)

    def pose(self, k: int):
        """``(x, y, yaw, v)`` at step ``k`` (clamped to the last step)."""
        k = min(k, len(self.x) - 1)
        return self.x[k], self.y[k], self.yaw[k], self.v[k]


def frenet_script(road, n: int, dt: float, *, id: int, role: str, s0: float, d0: float, v0: float,
                  speed_events=(), lane_events=(), size=(4.6, 1.9, 1.5)) -> ActorScript:
    """Build an actor that follows lanes at a scripted speed.

    Args:
        road: A :class:`avsim.road.Road`.
        n: Number of steps.
        dt: Step (s).
        id: Actor id.
        role: Role string.
        s0: Initial arclength (m).
        d0: Initial lateral offset (m).
        v0: Initial speed (m/s).
        speed_events: ``[(t, v_target, accel_limit), ...]`` sorted by ``t``; the
            speed moves toward ``v_target`` with the given |acceleration|.
        lane_events: ``[(t_start, duration, d_to), ...]`` quintic lateral moves.
        size: ``(length, width, height)``.

    Returns:
        An :class:`ActorScript`.
    """
    t = np.arange(n) * dt
    vs = np.zeros(n)
    v = v0
    ev = sorted(speed_events)
    tgt, lim, ei = v0, 3.0, 0
    for k in range(n):
        while ei < len(ev) and t[k] >= ev[ei][0]:
            tgt, lim = ev[ei][1], ev[ei][2]
            ei += 1
        v += max(-lim * dt, min(lim * dt, tgt - v))
        vs[k] = v
    s = s0 + np.concatenate([[0.0], np.cumsum(0.5 * (vs[1:] + vs[:-1]) * dt)])
    d = np.full(n, float(d0))
    cur = float(d0)
    for (ts, dur, dto) in sorted(lane_events):
        u = (t - ts) / dur
        frac = smooth5(u)
        d = np.where(u <= 0, d, cur + (dto - cur) * frac)
        cur = dto
    d = np.where(np.isnan(d), d0, d)
    x, y, rp = road.to_xy(s, d)
    ddot = np.gradient(d, dt)
    sdot = np.gradient(s, dt)
    yaw = rp + np.arctan2(ddot, np.maximum(sdot, 0.5))
    speed = np.hypot(np.gradient(x, dt), np.gradient(y, dt))
    speed[0] = speed[1] if n > 1 else speed[0]
    return ActorScript(id, role, x, y, yaw, speed, size[0], size[1], size[2], s, d)


_REGISTRY: dict = {}


def register(name):
    """Class decorator that registers a scenario family under ``name``."""
    def deco(cls):
        cls.name = name
        _REGISTRY[name] = cls
        return cls
    return deco


class Scenario:
    """Base class and factory of all scenario families.

    Use :meth:`Scenario.make`::

        env = Scenario.make("drive_course", seed=123)
        obs = env.reset()

    All scenarios are deterministic functions of ``(name, seed, params)``.
    """

    name = "base"
    dt = 0.05  # 20 Hz

    @staticmethod
    def make(name: str, seed: int, **params) -> "Scenario":
        """Create a scenario instance.

        Args:
            name: ``'fusion_night'``, ``'drive_course'`` or ``'parking_aa'``.
            seed: Integer seed. The seed picks random *details* (timings,
                positions, which sensor is faulty, noise draws); the difficulty
                is fixed by the family.
            **params: Family-specific overrides, see the Python API doc.

        Returns:
            A scenario object.
        """
        from . import scenarios  # noqa: F401  (registers families)
        if name not in _REGISTRY:
            raise KeyError(f"unknown scenario {name!r}; available: {sorted(_REGISTRY)}")
        return _REGISTRY[name](int(seed), **params)

    @staticmethod
    def names():
        """Names of the registered scenario families."""
        from . import scenarios  # noqa: F401
        return sorted(_REGISTRY)

    def __init__(self, seed: int, **params):
        self.seed = int(seed)
        self.params = dict(params)

    def describe(self) -> dict:
        """``{'name', 'seed', 'params'}`` as stored in logs."""
        return {"name": self.name, "seed": self.seed, "params": dict(self.params)}


def actor_dict(a: ActorScript, k: int, ndigits: int = 3) -> dict:
    """Frame record of an actor at step ``k`` (log schema)."""
    x, y, yaw, v = a.pose(k)
    r = lambda q: round(float(q), ndigits)  # noqa: E731
    return {"id": int(a.id), "role": a.role, "x": r(x), "y": r(y), "yaw": r(yaw), "v": r(v),
            "len": a.length, "wid": a.width, "hgt": a.height}
