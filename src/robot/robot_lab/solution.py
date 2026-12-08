"""Your code for the Robot branch: fill in every ``# BEGIN TODO n`` ... ``# END TODO n`` block.

The runtime guardrail sits between a VLA policy and the robot. Every control cycle the policy proposes an
action chunk (``H = 8`` displacement steps); the guard decides, before anything moves, whether that chunk may run.
If not, authority goes to the takeover controller for one chunk and comes back afterwards.

TODO 1  check_contract                      shape (8, 2) and finite, nothing else may pass
TODO 2  limit_reasons                       per-step speed and workspace limits
TODO 3  seg_circle_distance, swept_collision continuous (swept) obstacle check, not only the waypoints
TODO 4  guard                               all reasons for one case, sorted
TODO 5  chunk_uncertainty                   disagreement between K samples of the same policy
TODO 6  run_episode                         closed loop: guard + uncertainty -> takeover -> hand back
TODO 7  acc_uncertainty                     part D: one sample, compare with the previous chunk (VLA-FAIL ACC)
TODO 8  hand_back                           part E: resume the old belief, or re-perceive and replan (I3L, IL P4)
TODO 9  takeover_segments                   P5 labels: {trigger, start, end} for every takeover / repair run
TODO 10 switch_jerk                         part F: jerk at authority switches vs ordinary chunk boundaries
Bonus   repair_chunk                        keep the safe prefix, hold still for the rest
Bonus   blend_switch                        blend the first steps after a switch
"""
from __future__ import annotations

import numpy as np

from .world import FAULTS, HI, K_MAX, LO, MARGIN, STALE_MS, VMAX, H, Episode, execute, expert_chunk, toy_vla

__all__ = ["check_contract", "limit_reasons", "seg_circle_distance", "swept_collision", "guard",
           "chunk_uncertainty", "run_episode", "acc_uncertainty", "hand_back", "takeover_segments", "switch_jerk",
           "repair_chunk", "blend_switch", "HOLD_STEPS"]

HOLD_STEPS = 2     # replan hand-back: hold still this many steps while the fresh observation arrives


# ============================================================================ TODO 1 · contract
def check_contract(chunk) -> bool:
    """True only for a numeric array-like of shape ``(H, 2) = (8, 2)`` whose entries are all finite.

    ``None`` entries (how JSON stores NaN) count as not finite. Never raise: return False for anything odd.
    """
    # BEGIN TODO 1
    raise NotImplementedError("TODO 1 chưa làm")
    # END TODO 1


# ============================================================================ TODO 2 · limits
def limit_reasons(start, chunk) -> set:
    """Reasons from hard limits, for a chunk that already passed the contract.

    ``"speed"``      some step has length ``> VMAX`` (allow ``1e-9`` slack).
    ``"workspace"``  some point of the path (the start or any waypoint) has a coordinate ``< LO`` or ``> HI``.

    Returns:
        A set, empty if nothing is violated.
    """
    # BEGIN TODO 2
    raise NotImplementedError("TODO 2 chưa làm")
    # END TODO 2


# ============================================================================ TODO 3 · swept collision
def seg_circle_distance(p, q, c) -> float:
    """Shortest distance from point ``c`` to the segment ``p -> q`` (works when ``p == q``)."""
    # BEGIN TODO 3
    raise NotImplementedError("TODO 3 chưa làm")
    # END TODO 3


def swept_collision(start, chunk, obstacles, margin: float = MARGIN) -> bool:
    """True if any segment of the path comes within ``radius + margin`` of any obstacle (``<=`` counts).

    Checking only the waypoints is not enough: a step of 0.07 can pass through a disc of radius 0.02.
    """
    # BEGIN TODO 3
    raise NotImplementedError("TODO 3 chưa làm")
    # END TODO 3


# ============================================================================ TODO 4 · guard
def guard(case: dict, margin: float = MARGIN) -> list:
    """Every reason to reject this case, sorted alphabetically; ``[]`` means the chunk may run.

    ``case`` has ``start, obstacles, age_ms, action_chunk`` (other keys, like the oracle's answer, must be ignored).
    A malformed chunk gives exactly ``["contract"]`` (nothing else can be checked). Otherwise collect
    ``"stale"`` (``age_ms > STALE_MS``), the limit reasons and ``"collision"`` (swept, with ``margin``).
    """
    # BEGIN TODO 4
    raise NotImplementedError("TODO 4 chưa làm")
    # END TODO 4


# ============================================================================ TODO 5 · uncertainty
def chunk_uncertainty(samples) -> float:
    """Disagreement of ``K`` sampled chunks, array ``(K, H, 2)``, in workspace units.

    Turn every sample into its waypoints relative to the start (cumulative sum over steps). At each step take
    the mean distance of the K waypoints to their mean waypoint. Return the largest of these H values.
    Identical samples give 0.
    """
    # BEGIN TODO 5
    raise NotImplementedError("TODO 5 chưa làm")
    # END TODO 5


# ============================================================================ TODO 6 · closed loop
def run_episode(ep: Episode, tau: float, margin: float = MARGIN, repair=None, uncert: str = "ksample",
                handback: str = "replan", n_exec: int = H, latency: int = 0, policy=None, expert=None) -> dict:
    """Drive one episode. ``p`` is the true position, ``trail`` every position visited so far (``trail[0] = start``).
    Before the loop: ``belief = ep.observe_goal()`` (the goal the policy was told), ``prev = None``.
    ``policy`` (default ``toy_vla``) and ``expert`` (default ``expert_chunk``) are swappable: parts D and E plug in
    ``extras.ensemble_vla()`` and ``extras.SurrogateOperator``. Always call them through these two names.

    Each cycle (at most ``ep.MAX_CHUNKS``):

    0. If the previous cycle was a ``"takeover"``: ``belief, hold, reset = hand_back(ep, handback, belief)``;
       ``handbacks += 1``; if ``reset``: ``prev = None``; if ``hold > 0``: execute ``hold`` zero steps
       (label ``"hold"``, they count in ``steps``/``authority``).
    1. The policy sees the position ``latency`` steps old: ``p_obs = trail[max(0, len(trail) - 1 - latency)]``.
       ``k = K_MAX`` if ``uncert == "ksample"`` else ``1``; ``samples_drawn += k``;
       ``samples, age, fault = policy(ep, p_obs, k, belief, latency)``; the proposal is ``samples[0]``.
    2. ``u = chunk_uncertainty(samples)`` (``"ksample"``) or ``acc_uncertainty(*prev, samples[0])`` (``"acc"``,
       ``0.0`` when ``prev is None``). ``reasons = guard(case, margin)`` with
       ``{"start": p, "obstacles": ep.perceived, "age_ms": age, "action_chunk": samples[0]}`` (sensors only).
    3. Decide, in this order (``trigger`` is ``None`` for the policy):
       ``u > tau``           -> trigger ``"uncertainty"``, ``expert(p, ep.goal, ep.obstacles)``, ``"takeover"``
       ``reasons`` not empty -> trigger ``"guard"``; ``repair`` given and no ``"stale"`` ->
                                ``repair(p, samples[0], ep.perceived, margin)``, ``"repair"``; else takeover as above
       else                  -> ``samples[0]``, ``"policy"``
    4. Execute only the first ``n_exec`` steps: ``pts, event = execute(p, chunk[:n_exec], ep.obstacles)``; one label
       per executed step; extend ``trail``. Then ``ep.notify(cycle, who)``.
       ``prev = (samples[0], n_exec)`` after every cycle that is not a takeover; after a takeover keep ``prev``
       as it was (``hand_back`` decides whether to drop it).
    5. Stop with ``"collision"`` if ``event`` is not None, with ``"goal"`` if ``|p - ep.goal| < ep.GOAL_TOL``
       (true goal), else ``"timeout"`` after the last cycle.

    Returns a dict with exactly these keys:
        ``status`` (goal | collision | timeout), ``success``, ``collision`` (bool), ``n_chunks`` (cycles run),
        ``takeovers`` (expert cycles), ``trig_uncertainty``, ``trig_guard`` (counts), ``faults_run`` (cycles where
        the policy's own or repaired chunk ran while ``fault in FAULTS``), ``samples_drawn``, ``handbacks``,
        ``steps`` (= ``len(authority)``), ``authority`` (one str per executed step), ``segments``
        (``takeover_segments(authority, triggers)``, ``triggers`` = one trigger per executed step, ``None`` for
        policy and hold steps), ``log`` (one ``{"u", "fault", "who"}`` per cycle, ``u`` as float), ``path`` (``trail`` as a list of ``[x, y]``), ``min_clearance`` (smallest
        ``|point - center| - radius`` over every visited point and true obstacle).
    """
    # BEGIN TODO 6
    raise NotImplementedError("TODO 6 chưa làm")
    # END TODO 6


# ============================================================================ TODO 7 · single-sample uncertainty
def acc_uncertainty(prev_chunk, offset: int, chunk) -> float:
    """Action-chunk consistency with ONE sample (VLA-FAIL's ACC idea, simplified).

    ``prev_chunk`` was proposed ``offset`` steps ago from the point where those steps started; its steps
    ``offset .. H-1`` and the first ``H - offset`` steps of ``chunk`` should describe the same motion from here.
    Turn both overlaps into waypoints relative to the current point (cumulative sums) and return the largest
    distance between matching waypoints. No overlap (``offset >= H``) gives ``0.0``. Identical motion gives 0.
    """
    # BEGIN TODO 7
    raise NotImplementedError("TODO 7 chưa làm")
    # END TODO 7


# ============================================================================ TODO 8 · hand-back
def hand_back(ep: Episode, mode: str, belief):
    """What happens when authority comes back to the policy after a takeover. Returns ``(belief, hold, reset)``.

    ``"resume"``  keep the old goal belief, no hold, keep ``prev`` -> ``(belief, 0, False)``
    ``"replan"``  re-perceive (``ep.observe_goal()``), hold ``HOLD_STEPS`` steps while the new observation arrives,
                  drop the old chunk -> ``(new_belief, HOLD_STEPS, True)``
    Anything else: ``ValueError``.
    """
    # BEGIN TODO 8
    raise NotImplementedError("TODO 8 chưa làm")
    # END TODO 8


# ============================================================================ TODO 9 · authority segments
def takeover_segments(authority, triggers) -> list:
    """Every maximal run of steps whose label is ``"takeover"`` or ``"repair"`` (a run may mix the two).

    Returns ``[{"trigger": triggers[start], "start": start, "end": end}, ...]`` in order, ``end`` exclusive
    (step indices into ``authority``). ``"policy"`` and ``"hold"`` steps end a run.
    """
    # BEGIN TODO 9
    raise NotImplementedError("TODO 9 chưa làm")
    # END TODO 9


# ============================================================================ TODO 10 · jerk at switches
def switch_jerk(path, authority, n_exec: int = H, w: int = 3) -> dict:
    """Jerk (third difference of position) around authority switches and around ordinary chunk boundaries.

    ``path`` has ``len(authority) + 1`` points; step ``i`` moves ``path[i] -> path[i+1]``.
    ``j[t] = |path[t+3] - 3 path[t+2] + 3 path[t+1] - path[t]|`` for every valid ``t``.
    A *switch* is a step ``i >= 1`` with ``authority[i] != authority[i-1]``. A *boundary* is a step ``i >= 1`` with
    ``i % n_exec == 0`` that is not a switch. For each event take ``max j[t]`` over ``i - w <= t <= i + w``
    (valid ``t`` only; skip the event if none). Returns ``{"switch", "boundary"}`` (mean of those maxima, ``None``
    if no event) and ``{"n_switch", "n_boundary"}`` (events used).
    """
    # BEGIN TODO 10
    raise NotImplementedError("TODO 10 chưa làm")
    # END TODO 10


# ============================================================================ Bonus · repair
def repair_chunk(start, chunk, obstacles, margin: float = MARGIN) -> np.ndarray:
    """Keep the longest prefix of steps that is safe on its own, replace every later step by ``[0, 0]``.

    A step is safe if its length is ``<= VMAX``, its end point is inside ``[LO, HI]^2`` and its segment stays farther
    than ``radius + margin`` from every obstacle. The result always has shape ``(H, 2)`` and passes
    ``guard`` (given a fresh observation) whenever the start point itself is inside the workspace and farther than
    ``radius + margin`` from every obstacle.
    """
    # BEGIN BONUS
    raise NotImplementedError("Bonus chưa làm")
    # END BONUS


# ============================================================================ Bonus · blend
def blend_switch(prev_step, chunk, n: int = 3) -> np.ndarray:
    """Soften a switch: step ``i < n`` becomes ``(1 - a) * prev_step + a * chunk[i]`` with ``a = (i + 1) / (n + 1)``;
    later steps are unchanged. ``prev_step`` is the last executed step ``(2,)``. Returns a new ``(H, 2)`` array.
    The blended chunk must still go through ``guard`` before it runs.
    """
    # BEGIN BONUS
    raise NotImplementedError("Bonus chưa làm")
    # END BONUS
