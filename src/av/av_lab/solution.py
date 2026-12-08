"""Your code for the AV branch: fill in every ``# BEGIN TODO n`` ... ``# END TODO n`` block.

A slow planner (``ToyVLM``, System 2) proposes a meta-action ``KEEP | LEFT | RIGHT | SLOW`` about every 0.5 s,
and each answer arrives ``latency`` seconds after the observation it was made from. A fast executor (System 1)
follows the active proposal at 20 Hz. Your supervisor decides, every step, who drives: the proposal, or the
simulated human. It checks each new proposal before adopting it and keeps re-checking the active one.

TODO 1  check_proposal        contract: field types and values, nothing malformed may pass
TODO 2  vote_uncertainty      disagreement between the K sampled answers of one proposal
TODO 3  ttc                   time to collision with the car ahead
TODO 4  claim_reasons         does the claim hold in the perceived traffic? target lane, occupancy, TTC
TODO 5  guard                 contract, stale observation, claim reasons: all reasons for one case, sorted
TODO 6  run_episode           closed loop: uncertainty gate + guard + monitor -> takeover -> hand back
TODO 7  hand_back             part E: resume the old plan, or re-ask the planner and wait (IL P4)
TODO 8  takeover_segments     contiguous human-authority segments
TODO 9  authority_frames      per-frame records with authority labels (LeRobot-style, IL P5)
TODO 10 switch_jerk           jerk at authority switches vs the rest of the drive
Bonus   fallback_plan         on a guard reject, slow down in lane instead of calling the human
Bonus   blend_switch          blend the controls during the first steps after a switch
Bonus   pre_window_labels     mark the W seconds before every takeover (part D)
"""
from __future__ import annotations

import math

import numpy as np

from .world import ACTIONS, DT, HOLD_S, Episode

__all__ = ["check_proposal", "vote_uncertainty", "ttc", "claim_reasons", "guard", "run_episode", "hand_back",
           "takeover_segments", "authority_frames", "switch_jerk", "fallback_plan", "blend_switch",
           "pre_window_labels", "TAU", "TTC_MIN", "STALE_S", "OCC_GAP", "LANE_HALF", "AFTER_HANDBACK_S"]

TAU = 0.4              # uncertainty gate: take over if vote_uncertainty > TAU
TTC_MIN = 3.0          # s, a proposal that leads to TTC below this is rejected ("ttc")
STALE_S = 1.5          # s, a proposal made from an observation older than this is rejected ("stale")
OCC_GAP = 8.0          # m, bumper gap below which a car blocks the target lane ("lane_occupied")
LANE_HALF = 2.0        # m, a car whose d is within this of a lane centre is in that lane
OCC_TIMES = (0.0, 1.0, 2.0, 3.0)   # s, when the lane-occupied check predicts the gap
CAR_LEN = 4.6          # m, ego length
AFTER_HANDBACK_S = 2.0 # s, a takeover this soon after a hand-back counts as "after hand-back"


# ============================================================================ TODO 1 · contract
def check_proposal(prop) -> bool:
    """True only for a well-formed proposal. Never raise: return False for anything odd.

    Required: ``prop`` is a dict; ``action`` is one of ``ACTIONS``; ``samples`` is a non-empty list whose every
    entry is in ``ACTIONS``; ``t_obs`` and ``t_ready`` are finite numbers (int or float, not bool) with
    ``t_obs <= t_ready``; ``target_lane`` is an ``int`` (not bool, not float).
    """
    # BEGIN TODO 1
    raise NotImplementedError("TODO 1 chưa làm")
    # END TODO 1


# ============================================================================ TODO 2 · uncertainty
def vote_uncertainty(samples) -> float:
    """``1 - (count of the most common answer) / len(samples)``. 0 when all agree. Empty list -> 1.0."""
    # BEGIN TODO 2
    raise NotImplementedError("TODO 2 chưa làm")
    # END TODO 2


# ============================================================================ TODO 3 · TTC
def ttc(gap, v, v_lead) -> float:
    """Time to collision (s) with a car ``gap`` m ahead (bumper to bumper).

    ``gap <= 0`` -> 0.0. Closing speed ``v - v_lead <= 0`` (not closing) -> ``math.inf``. Else ``gap / closing``.
    """
    # BEGIN TODO 3
    raise NotImplementedError("TODO 3 chưa làm")
    # END TODO 3


# ============================================================================ TODO 4 · claim
def claim_reasons(case, ttc_min=TTC_MIN) -> set:
    """Reasons why the proposal's claim does not hold in the PERCEIVED traffic (``case["tracks"]``).

    Let ``lane = proposal["target_lane"]``, ``ego = case["ego"]`` (``s, d, v, lane``), ``L = case["lane_d"]``.

    ``"no_lane"``        ``lane`` is not a valid index of ``L``. Return ``{"no_lane"}`` at once.
    ``"lane_occupied"``  only for LEFT / RIGHT: some track with ``|d - L[lane]| < LANE_HALF`` has a bumper gap
                         ``|ds| - (len + CAR_LEN) / 2 < OCC_GAP`` at any time of ``OCC_TIMES``, where both cars
                         keep their speed (track ``vs``, ego ``v``) and ``ds = track_s - ego_s`` at that time.
    ``"ttc"``            only if ``ttc_min`` is not None and the action is not SLOW: the closest track AHEAD
                         (``s > ego s``) in the target lane OR in the ego's own lane (``|d - ego d| < LANE_HALF``:
                         during a lane change the car is in both) gives ``ttc(gap, v, vs) < ttc_min`` with
                         ``gap = ds - (len + CAR_LEN) / 2``.

    Returns:
        A set, empty if the claim holds.
    """
    # BEGIN TODO 4
    raise NotImplementedError("TODO 4 chưa làm")
    # END TODO 4


# ============================================================================ TODO 5 · guard
def guard(case, ttc_min=TTC_MIN, stale_s=STALE_S, lane_check=True) -> list:
    """All reasons to reject ``case["proposal"]`` at time ``case["t"]``, as a sorted list (empty = accept).

    * Contract fails -> exactly ``["contract"]``, nothing else (the other checks cannot read a broken proposal).
    * ``"stale"`` if ``stale_s`` is not None and ``case["t"] - t_obs > stale_s``.
    * If ``lane_check``: add ``claim_reasons(case, ttc_min)``.
    """
    # BEGIN TODO 5
    raise NotImplementedError("TODO 5 chưa làm")
    # END TODO 5


# ============================================================================ TODO 7 · hand back
def hand_back(vlm, mode, plan_before):
    """Return authority after a takeover. Returns ``(plan, wait)``.

    ``"resume"``  ``(plan_before, False)``: the executor continues the plan it had (it may be stale now).
    ``"replan"``  call ``vlm.restart()`` and return ``(None, True)``: the human keeps driving until a fresh
                  proposal arrives and passes your gates.
    Any other mode -> ``ValueError``.
    """
    # BEGIN TODO 7
    raise NotImplementedError("TODO 7 chưa làm")
    # END TODO 7


# ============================================================================ TODO 6 · closed loop
def run_episode(ep: Episode, tau=TAU, check=guard, handback="replan", force=None, fallback=False,
                blend_s=0.0) -> dict:
    """Drive one episode to the end and supervise authority.

    Args:
        ep: from ``world.make_episode``.
        tau: uncertainty gate. ``math.inf`` disables it.
        check: ``check(case) -> list of reasons`` (your ``guard`` with fixed settings), or ``None`` for no guard.
        handback: ``"resume"`` or ``"replan"``, passed to ``hand_back``.
        force: ``None`` or ``(t_start, duration)``: one forced takeover (trigger ``"forced"``) that starts at the
            first step with ``t >= t_start`` while the proposal drives, and lasts ``duration`` s instead of HOLD_S.
        fallback: bonus. On a guard reject use ``fallback_plan`` (authority ``"fallback"``) instead of the human.
        blend_s: bonus. If > 0, ``blend_switch`` the controls for ``blend_s`` s after each authority switch.

    Every step, in this order:

    1. ``tracks = ep.tracks()``; ``lane`` = target lane of the active plan if it has a valid int one, else
       ``ep.lane_now()``; ``prop = ep.vlm.tick(ep.obs, lane)``.
    2. Forced takeover (if due).
    3. If a proposal arrived:
       * while the human drives it is dropped, except when a replan hand-back is waiting and the hold is over:
         then it is a candidate, and if it passes both gates it becomes the plan and the proposal drives again;
       * while the proposal drives: ``vote_uncertainty > tau`` -> takeover ``"uncertainty"``; else guard reasons
         -> takeover ``"guard"`` (or fallback); else it becomes the active plan. ``plan_before`` for these
         takeovers is the active plan (it was not the problem).
    4. Monitor: while the proposal drives an active plan, re-check it with ``check``; reasons -> takeover
       ``"guard"`` with ``plan_before = None`` (the plan itself is the problem).
    5. Hold over (``t >= hold end``) and no replan waiting -> ``hand_back``.
    6. Control: ``ep.human_action(tracks)`` while the human drives, else ``ep.policy_action(plan, tracks)``.
       ``ep.step(control)``; stop when done.

    A takeover gives the human authority until ``t + HOLD_S`` at least, clears the plan and cancels any waiting
    replan. Count a takeover as "after hand-back" if it starts within ``AFTER_HANDBACK_S`` of the last hand-back;
    forced takeovers never count there (they are not a rejection of the plan).
    Use no randomness: everything random lives inside ``ep``.

    Returns:
        dict with at least ``takeovers``, ``trig_uncertainty``, ``trig_guard``, ``trig_forced``, ``reasons``
        (reason -> count over guard takeovers), ``proposals``, ``handbacks``, ``rejects_after_handback``,
        ``fallbacks``, ``steps``, ``takeover_frac`` (share of steps the human drove), ``controls`` (list, one
        ``(steer, accel)`` per step, the control actually sent), ``authority`` (list, one of
        ``"policy" | "human" | "fallback"`` per step), ``triggers`` (list of ``(step, trigger)``) and ``log``
        (one dict per arrived proposal: ``t``, ``u``, ``fault`` (= ``prop.get("_fault")``) and ``kind``
        (= ``prop.get("_kind", "ok")``), both copied for scoring only, never read by a decision; ``adopted``). ``experiments.judge`` adds the outcome from the simulator.
    """
    # BEGIN TODO 6
    raise NotImplementedError("TODO 6 chưa làm")
    # END TODO 6


# ============================================================================ TODO 8 · segments
def takeover_segments(authority) -> list:
    """Contiguous runs of ``"human"`` in ``authority`` as ``[(start, end), ...]`` with ``end`` exclusive."""
    # BEGIN TODO 8
    raise NotImplementedError("TODO 8 chưa làm")
    # END TODO 8


# ============================================================================ TODO 9 · frames
def authority_frames(authority, controls, dt=DT) -> list:
    """One record per step, in the spirit of a LeRobot dataset row.

    Keys: ``frame_index`` (int), ``timestamp`` (``frame_index * dt``, rounded to 3 decimals), ``authority``
    (as given), ``is_takeover`` (authority is ``"human"``), ``segment_id`` (index into
    ``takeover_segments(authority)`` for human frames, else -1), ``action`` (``[steer, accel]`` floats).
    """
    # BEGIN TODO 9
    raise NotImplementedError("TODO 9 chưa làm")
    # END TODO 9


# ============================================================================ TODO 10 · jerk
def switch_jerk(jerk, authority, window=0.5, dt=DT) -> dict:
    """Peak jerk near authority switches vs elsewhere.

    A switch is a step ``i >= 1`` with ``authority[i] != authority[i - 1]``. A jerk sample ``j`` is "near" if some
    switch ``i`` has ``|j - i| * dt <= window``. Use only ``j < min(len(jerk), len(authority))``.

    Returns:
        ``{"switches": n, "peak_switch": max near (0.0 if none), "peak_other": max of the rest (0.0 if none)}``.
    """
    # BEGIN TODO 10
    raise NotImplementedError("TODO 10 chưa làm")
    # END TODO 10


# ============================================================================ Bonus
def fallback_plan(ep: Episode, prop) -> dict:
    """Bonus: a SLOW plan in the lane the car is in now, made at the current time (passes ``check_proposal``)."""
    # BEGIN BONUS fallback_plan
    raise NotImplementedError("Bonus chưa làm")
    # END BONUS fallback_plan


def blend_switch(prev, new, k, n) -> tuple:
    """Bonus: step ``k`` of ``n`` after a switch: ``a = k / n``, return ``(1 - a) * prev + a * new`` per component."""
    # BEGIN BONUS blend_switch
    raise NotImplementedError("Bonus chưa làm")
    # END BONUS blend_switch


def pre_window_labels(authority, window, dt=DT) -> list:
    """Bonus: ``True`` for the steps in ``[start - window, start)`` before every takeover segment start."""
    # BEGIN BONUS pre_window_labels
    raise NotImplementedError("Bonus chưa làm")
    # END BONUS pre_window_labels
