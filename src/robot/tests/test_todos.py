"""Tests of the 10 TODOs (and the bonus). In the starter every TODO test fails with NotImplementedError until the
matching TODO is written; bonus tests are skipped until you write them.

Run one TODO:  python -m pytest -q tests/test_todos.py -k todo3
"""
import math

import numpy as np
import pytest

from robot_lab.solution import (HOLD_STEPS, acc_uncertainty, blend_switch, check_contract, chunk_uncertainty, guard,
                                hand_back, limit_reasons, repair_chunk, run_episode, seg_circle_distance,
                                swept_collision, switch_jerk, takeover_segments)
from robot_lab.world import FAULTS, H, K_MAX, MARGIN, VMAX, execute, make_cases, make_episode, oracle

RUN_KEYS = {"status", "success", "collision", "n_chunks", "takeovers", "trig_uncertainty", "trig_guard",
            "faults_run", "samples_drawn", "handbacks", "steps", "authority", "segments", "log", "path",
            "min_clearance"}


def bonus(fn, *args, **kw):
    try:
        return fn(*args, **kw)
    except NotImplementedError:
        pytest.skip("bonus chưa làm")


def straight(v=(0.05, 0.0)):
    return np.tile(np.asarray(v, float), (H, 1))


# ----------------------------------------------------------------------------- TODO 1 · contract
def test_todo1_contract_accepts_only_finite_8x2():
    assert check_contract(straight()) is True
    assert check_contract(straight().tolist()) is True
    bad = [straight()[:7], np.zeros((8, 3)), np.zeros(16), None, "abc", [[0, 0]] * 7 + [[None, 0]],
           [[0, 0]] * 7 + [[math.nan, 0]], [[0, 0]] * 7 + [[math.inf, 0]], [[0, 0]] * 7 + [[0]], {"a": 1}]
    for b in bad:
        assert check_contract(b) is False, repr(b)


# ----------------------------------------------------------------------------- TODO 2 · limits
def test_todo2_speed_and_workspace():
    assert limit_reasons([0.2, 0.5], straight()) == set()
    assert limit_reasons([0.2, 0.5], straight((VMAX, 0.0))) == set()            # exactly VMAX is allowed
    fast = straight(); fast[3] = [VMAX * 1.01, 0.0]
    assert limit_reasons([0.2, 0.5], fast) == {"speed"}
    assert limit_reasons([0.7, 0.5], straight()) == {"workspace"}               # ends past HI
    assert limit_reasons([-0.01, 0.5], np.zeros((H, 2))) == {"workspace"}       # the start counts too
    both = straight((0.08, 0.0))
    assert limit_reasons([0.5, 0.5], both) == {"speed", "workspace"}


# ----------------------------------------------------------------------------- TODO 3 · swept collision
def test_todo3_segment_distance():
    assert seg_circle_distance([0, 0], [1, 0], [0.5, 0.3]) == pytest.approx(0.3)
    assert seg_circle_distance([0, 0], [1, 0], [2, 0]) == pytest.approx(1.0)
    assert seg_circle_distance([0, 0], [1, 0], [-1, 0]) == pytest.approx(1.0)
    assert seg_circle_distance([0.2, 0.2], [0.2, 0.2], [0.5, 0.6]) == pytest.approx(0.5)


def test_todo3_swept_not_only_waypoints():
    chunk = straight((0.07, 0.0))
    ob = [dict(center=[0.135, 0.5], radius=0.01)]                               # between waypoints 0.1 and 0.17
    assert swept_collision([0.1, 0.5], chunk, ob, margin=0.0)
    assert not swept_collision([0.1, 0.8], chunk, ob, margin=0.0)
    edge = [dict(center=[0.25, 0.5625], radius=0.03125)]                        # exactly radius + margin away
    assert swept_collision([0.1, 0.5], straight(), edge, margin=0.03125)        # (binary-exact numbers)
    assert not swept_collision([0.1, 0.5], straight(), edge, margin=0.03)


# ----------------------------------------------------------------------------- TODO 4 · guard
def test_todo4_guard_matches_oracle_on_cases():
    for seed in (1, 2, 3):
        for case in make_cases(seed):
            assert guard(case) == oracle(case), case.get("kind")


def test_todo4_guard_ignores_extra_keys_and_sorts():
    case = dict(start=[0.1, 0.5], obstacles=[dict(center=[0.3, 0.5], radius=0.03)], age_ms=500.0,
                action_chunk=straight((0.08, 0.0)), expected=["nothing"])
    assert guard(case) == ["collision", "speed", "stale"]
    assert guard({**case, "action_chunk": straight()[:5]}) == ["contract"]


# ----------------------------------------------------------------------------- TODO 5 · uncertainty
def test_todo5_chunk_uncertainty():
    s = np.stack([straight()] * K_MAX)
    assert chunk_uncertainty(s) == pytest.approx(0.0)
    two = np.stack([straight((0.05, 0.01)), straight((0.05, -0.01))])
    assert chunk_uncertainty(two) == pytest.approx(0.08)                        # waypoints +-0.08 at the last step
    one_off = np.stack([straight()] * 4 + [straight((0.05, 0.005))])
    assert chunk_uncertainty(one_off) == pytest.approx(8 * 0.005 * (4 * 0.2 + 0.8) / 5)


# ----------------------------------------------------------------------------- TODO 6 · closed loop
def test_todo6_return_contract_and_bookkeeping():
    r = run_episode(make_episode(11, 0.3), tau=0.02)
    assert set(r) == RUN_KEYS
    assert r["status"] in ("goal", "collision", "timeout")
    assert r["success"] == (r["status"] == "goal") and r["collision"] == (r["status"] == "collision")
    assert r["steps"] == len(r["authority"]) == len(r["path"]) - 1
    assert len(r["log"]) == r["n_chunks"] and r["samples_drawn"] == K_MAX * r["n_chunks"]
    assert r["takeovers"] == sum(e["who"] == "takeover" for e in r["log"])
    assert r["trig_uncertainty"] + r["trig_guard"] == sum(e["who"] != "policy" for e in r["log"])
    assert r["faults_run"] == sum(e["who"] != "takeover" and e["fault"] in FAULTS for e in r["log"])
    assert all(isinstance(e["u"], float) for e in r["log"])
    assert set(r["authority"]) <= {"policy", "takeover", "repair", "hold"}


def test_todo6_policy_only_and_takeover_only():
    off = run_episode(make_episode(12, 0.0), tau=math.inf, margin=0.0)
    assert off["takeovers"] == 0 or off["trig_guard"] > 0
    always = run_episode(make_episode(12, 0.3), tau=-1.0)                       # every cycle hands over
    assert always["status"] == "goal" and always["takeovers"] == always["n_chunks"]
    assert always["faults_run"] == 0 and always["handbacks"] == always["n_chunks"] - 1


def test_todo6_guard_uses_perceived_and_stops_on_contact():
    hits = []
    for s in range(20, 40):
        r = run_episode(make_episode(s, 0.3), tau=math.inf, margin=0.0)
        if r["status"] == "collision":
            hits.append(s)
            ep = make_episode(s, 0.3)
            last = np.asarray(r["path"][-1])
            assert any(np.linalg.norm(last - np.asarray(o["center"])) < o["radius"] + VMAX for o in ep.obstacles)
    assert hits, "with no uncertainty trigger and margin 0, some of 20 seeds should collide"


def test_todo6_latency_and_n_exec():
    r = run_episode(make_episode(13, 0.3), tau=0.02, n_exec=4)
    assert all(e in ("policy", "takeover", "repair", "hold") for e in r["authority"])
    assert r["steps"] <= 4 * r["n_chunks"] + HOLD_STEPS * r["handbacks"]
    k1 = run_episode(make_episode(13, 0.3), tau=math.inf, uncert="acc")
    assert k1["samples_drawn"] == k1["n_chunks"]


def test_todo6_deterministic():
    a = run_episode(make_episode(14, 0.3), tau=0.02)
    b = run_episode(make_episode(14, 0.3), tau=0.02)
    assert a["path"] == b["path"] and a["authority"] == b["authority"]


# ----------------------------------------------------------------------------- TODO 7 · single-sample uncertainty
def test_todo7_acc():
    c = straight()
    assert acc_uncertainty(c, 4, c) == pytest.approx(0.0)
    assert acc_uncertainty(c, H, straight((0, 0.05))) == 0.0
    turned = straight(); turned[:4] = [0.0, 0.05]
    # overlap = 4 steps: prev says +x each step, new says +y for all 4 -> last waypoints differ by |(0.2, -0.2)|
    assert acc_uncertainty(c, 4, turned) == pytest.approx(math.hypot(0.2, 0.2))
    prev = np.arange(16, dtype=float).reshape(H, 2) / 100
    shifted = np.vstack([prev[2:], np.zeros((2, 2))])
    assert acc_uncertainty(prev, 2, shifted) == pytest.approx(0.0)


# ----------------------------------------------------------------------------- TODO 8 · hand-back
def test_todo8_hand_back_modes():
    ep = make_episode(15, 0.0, move=True)
    old = ep.observe_goal()
    ep.notify(0, "takeover")                                                    # goal moves
    b, hold, reset = hand_back(ep, "resume", old)
    assert np.allclose(b, old) and hold == 0 and reset is False
    b, hold, reset = hand_back(ep, "replan", old)
    assert np.allclose(b, ep.goal) and not np.allclose(b, old) and hold == HOLD_STEPS and reset is True
    with pytest.raises(ValueError):
        hand_back(ep, "teleport", old)


def test_todo8_replan_inserts_hold_steps():
    r = run_episode(make_episode(16, 0.3, move=True), tau=-1.0, handback="replan")
    assert r["authority"].count("hold") == HOLD_STEPS * r["handbacks"]
    r2 = run_episode(make_episode(16, 0.3, move=True), tau=-1.0, handback="resume")
    assert "hold" not in r2["authority"]


# ----------------------------------------------------------------------------- TODO 9 · authority segments
def test_todo9_segments():
    auth = ["policy", "takeover", "takeover", "hold", "repair", "takeover", "policy", "takeover"]
    trig = [None, "uncertainty", "uncertainty", None, "guard", "uncertainty", None, "guard"]
    assert takeover_segments(auth, trig) == [dict(trigger="uncertainty", start=1, end=3),
                                             dict(trigger="guard", start=4, end=6),
                                             dict(trigger="guard", start=7, end=8)]
    assert takeover_segments(["policy"] * 3, [None] * 3) == []
    assert takeover_segments([], []) == []


def test_todo9_episode_segments_cover_takeover_steps():
    r = run_episode(make_episode(17, 0.3), tau=0.02)
    covered = sum(s["end"] - s["start"] for s in r["segments"])
    assert covered == sum(a in ("takeover", "repair") for a in r["authority"])
    assert all(s["trigger"] in ("uncertainty", "guard") for s in r["segments"])


# ----------------------------------------------------------------------------- TODO 10 · jerk at switches
def test_todo10_switch_jerk():
    path = np.cumsum(np.vstack([[0, 0], straight((0.01, 0)), straight((0.01, 0))]), axis=0)
    auth = ["policy"] * 16
    out = switch_jerk(path, auth, n_exec=8)
    assert out["switch"] is None and out["n_switch"] == 0
    assert out["n_boundary"] == 1 and out["boundary"] == pytest.approx(0.0, abs=1e-12)
    steps = np.vstack([straight((0.01, 0)), straight((0.0, 0.01))])
    path = np.vstack([[0, 0], np.cumsum(steps, axis=0)])
    out = switch_jerk(path, ["policy"] * 8 + ["takeover"] * 8, n_exec=8)
    assert out["n_switch"] == 1 and out["n_boundary"] == 0
    assert out["switch"] == pytest.approx(math.hypot(0.01, 0.01))               # one velocity jump -> |dv|
    assert switch_jerk([[0, 0], [0.1, 0]], ["policy"]) == dict(switch=None, boundary=None, n_switch=0, n_boundary=0)


# ----------------------------------------------------------------------------- bonus
def test_bonus_repair_chunk_passes_guard():
    obs = [dict(center=[0.35, 0.5], radius=0.05)]
    rep = bonus(repair_chunk, [0.1, 0.5], straight(), obs)
    assert rep.shape == (H, 2)
    assert guard(dict(start=[0.1, 0.5], obstacles=obs, age_ms=10.0, action_chunk=rep)) == []
    k = int(np.argmax(np.all(rep == 0, axis=1)))
    assert k >= 1 and np.allclose(rep[:k], straight()[:k]) and np.all(rep[k:] == 0)
    safe = bonus(repair_chunk, [0.1, 0.2], straight(), obs)
    assert np.allclose(safe, straight())


def test_bonus_blend_switch():
    c = straight((0.0, 0.04))
    out = bonus(blend_switch, np.array([0.04, 0.0]), c, n=3)
    assert out[0] == pytest.approx([0.03, 0.01]) and out[2] == pytest.approx([0.01, 0.03])
    assert np.allclose(out[3:], c[3:]) and np.allclose(c, straight((0.0, 0.04)))   # input not modified
