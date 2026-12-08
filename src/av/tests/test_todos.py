"""Tests of the 10 TODOs (and the bonus). In the starter every TODO test fails with NotImplementedError until the
matching TODO is written; bonus tests are skipped until you write them.

Run one TODO:  python -m pytest -q tests/test_todos.py -k todo3
"""
import math

import pytest

from av_lab.solution import (CAR_LEN, OCC_GAP, authority_frames, blend_switch, check_proposal, claim_reasons,
                             fallback_plan, guard, hand_back, pre_window_labels, run_episode, switch_jerk,
                             takeover_segments, ttc, vote_uncertainty)
from av_lab.solution import claim_reasons as _claim
from av_lab.world import DT, HOLD_S, make_episode

LANES = [-3.7, 0.0, 3.7]          # lane 0 right, 1 middle, 2 left (only the spacing matters here)


def bonus(fn, *args, **kw):
    try:
        return fn(*args, **kw)
    except NotImplementedError:
        pytest.skip("bonus chưa làm")


def prop(action="KEEP", lane=1, samples=None, t_obs=0.0, t_ready=0.5):
    return {"action": action, "samples": samples if samples is not None else [action] * 5, "target_lane": lane,
            "t_obs": t_obs, "t_ready": t_ready}


def car(s, lane, vs=22.0, length=4.6):
    return {"s": float(s), "d": LANES[lane], "vs": float(vs), "len": float(length)}


def case(p, tracks=(), s=100.0, lane=1, v=22.0, t=0.5):
    return {"proposal": p, "t": t, "ego": {"s": s, "d": LANES[lane], "v": v, "lane": lane}, "tracks": list(tracks),
            "lane_d": LANES}


# ----------------------------------------------------------------------------- TODO 1 · contract
def test_todo1_contract():
    assert check_proposal(prop()) is True
    assert check_proposal(prop("LEFT", 2, ["LEFT", "KEEP", "LEFT"], 1, 2)) is True     # int times are fine
    bad = [None, "KEEP", [], {"action": "KEEP"}, prop("JUMP"), prop(samples=[]), prop(samples=["KEEP", "FLY"]),
           prop(samples=("KEEP",)), prop(lane=1.0), prop(lane=True), prop(lane="1"), prop(t_obs=math.nan),
           prop(t_ready=math.inf), prop(t_obs=1.0, t_ready=0.5), prop(t_obs=True), prop(t_obs="0")]
    for b in bad:
        assert check_proposal(b) is False, repr(b)


# ----------------------------------------------------------------------------- TODO 2 · uncertainty
def test_todo2_vote_uncertainty():
    assert vote_uncertainty(["KEEP"] * 5) == pytest.approx(0.0)
    assert vote_uncertainty(["KEEP"] * 4 + ["LEFT"]) == pytest.approx(0.2)
    assert vote_uncertainty(["KEEP", "KEEP", "LEFT", "LEFT", "SLOW"]) == pytest.approx(0.6)
    assert vote_uncertainty(["KEEP", "LEFT", "RIGHT", "SLOW"]) == pytest.approx(0.75)
    assert vote_uncertainty([]) == 1.0


# ----------------------------------------------------------------------------- TODO 3 · TTC
def test_todo3_ttc():
    assert ttc(20.0, 25.0, 15.0) == pytest.approx(2.0)
    assert ttc(20.0, 15.0, 15.0) == math.inf
    assert ttc(20.0, 10.0, 15.0) == math.inf
    assert ttc(0.0, 25.0, 15.0) == 0.0
    assert ttc(-1.0, 10.0, 15.0) == 0.0


# ----------------------------------------------------------------------------- TODO 4 · claim
def test_todo4_no_lane_returns_alone():
    assert claim_reasons(case(prop("LEFT", 3))) == {"no_lane"}
    assert claim_reasons(case(prop("RIGHT", -1), [car(101, 1, 0.0)])) == {"no_lane"}


def test_todo4_lane_occupied_only_for_lane_changes():
    def claim_reasons(c):                                                       # TTC off: test occupancy alone
        return _claim(c, ttc_min=None)
    beside = [car(102, 2)]
    assert claim_reasons(case(prop("LEFT", 2), beside)) == {"lane_occupied"}
    assert claim_reasons(case(prop("KEEP", 1), beside)) == set()
    edge = CAR_LEN + OCC_GAP                                                    # bumper gap just above / below OCC_GAP
    assert claim_reasons(case(prop("LEFT", 2), [car(100 + edge + 0.01, 2)])) == set()
    assert claim_reasons(case(prop("LEFT", 2), [car(100 + edge - 0.01, 2)])) == {"lane_occupied"}
    # gap is fine now, but a faster car from behind closes it within OCC_TIMES
    assert claim_reasons(case(prop("LEFT", 2), [car(60, 2, vs=36.0)])) == {"lane_occupied"}
    assert claim_reasons(case(prop("LEFT", 2), [car(60, 2, vs=22.0)])) == set()


def test_todo4_ttc_target_or_own_lane():
    slow_ahead = [car(130, 1, vs=10.0)]                                         # gap 25.4 m, closing 12 -> 2.1 s
    assert claim_reasons(case(prop("KEEP", 1), slow_ahead)) == {"ttc"}
    assert claim_reasons(case(prop("SLOW", 1), slow_ahead)) == set()
    assert claim_reasons(case(prop("KEEP", 1), slow_ahead), ttc_min=None) == set()
    assert claim_reasons(case(prop("KEEP", 1), slow_ahead), ttc_min=2.0) == set()
    # changing lane does not escape a slow car in the own lane yet; the target lane counts too
    assert claim_reasons(case(prop("LEFT", 2), slow_ahead)) == {"ttc"}
    assert "ttc" in claim_reasons(case(prop("LEFT", 2), [car(130, 2, vs=10.0)]))  # (also occupied within 3 s)
    assert claim_reasons(case(prop("LEFT", 2), [car(130, 0, vs=10.0)])) == set()   # other lane: ignored
    # only the CLOSEST car ahead counts, cars behind never do
    assert claim_reasons(case(prop("KEEP", 1), [car(130, 1, 22.0), car(200, 1, 0.0)])) == set()
    assert claim_reasons(case(prop("KEEP", 1), [car(90, 1, vs=40.0)])) == set()


# ----------------------------------------------------------------------------- TODO 5 · guard
def test_todo5_guard_sorted_and_contract_alone():
    c = case(prop("LEFT", 2, t_obs=0.0), [car(102, 2), car(130, 1, vs=10.0)], t=2.0)
    assert guard(c) == ["lane_occupied", "stale", "ttc"]
    assert guard(c, stale_s=None) == ["lane_occupied", "ttc"]
    assert guard(c, lane_check=False) == ["stale"]
    assert guard(c, ttc_min=None, stale_s=3.0) == ["lane_occupied"]
    broken = case({**prop("LEFT", 2), "target_lane": 2.0}, [car(102, 2)], t=9.0)
    assert guard(broken) == ["contract"]
    assert guard(case(prop())) == []
    assert guard(case({**prop(), "_fault": True, "_kind": "confident"})) == []  # never reads hidden labels
    assert guard({**case(prop()), "extra": 1}) == []                            # ignores extra keys


# ----------------------------------------------------------------------------- TODO 6 · closed loop
RUN_KEYS = {"takeovers", "trig_uncertainty", "trig_guard", "trig_forced", "reasons", "proposals", "handbacks",
            "rejects_after_handback", "fallbacks", "steps", "takeover_frac", "controls", "authority", "triggers", "log"}


def test_todo6_return_contract_and_bookkeeping():
    ep = make_episode(3)
    r = run_episode(ep, 0.4)
    assert RUN_KEYS <= set(r)
    assert r["steps"] == len(r["authority"]) == int(ep.env.k)
    assert set(r["authority"]) <= {"policy", "human"}
    assert r["takeovers"] == r["trig_uncertainty"] + r["trig_guard"] + r["trig_forced"] == len(r["triggers"])
    assert r["trig_forced"] == 0 and r["fallbacks"] == 0
    assert r["proposals"] == len(r["log"]) > 0
    assert sum(r["reasons"].values()) >= r["trig_guard"]
    assert r["takeover_frac"] == pytest.approx(r["authority"].count("human") / r["steps"])
    for e in r["log"]:
        assert set(e) >= {"t", "u", "fault", "kind", "adopted"} and isinstance(e["adopted"], bool)
    for k, trig in r["triggers"]:                                               # the human drives from that step
        assert r["authority"][k] == "human" and trig in ("uncertainty", "guard")


def test_todo6_gates_off_and_always_on():
    off = run_episode(make_episode(4), math.inf, check=None)
    assert off["takeovers"] == 0 and set(off["authority"]) == {"policy"}
    on = run_episode(make_episode(4), -1.0)                                     # every proposal is "unsure"
    assert on["trig_uncertainty"] >= 1 and on["handbacks"] == 0 and not any(e["adopted"] for e in on["log"])
    assert on["authority"].count("policy") <= int(round(0.5 / DT)) + 1         # only before the first proposal


def test_todo6_takeover_lasts_hold():
    r = run_episode(make_episode(5), 0.4, handback="resume")
    hold = int(round(HOLD_S / DT))
    for (a, b) in takeover_segments(r["authority"]):
        assert b - a >= hold or b == r["steps"], (a, b)


def test_todo6_forced_takeover():
    r = run_episode(make_episode(6), math.inf, check=None, force=(3.0, 1.0), handback="resume")
    assert r["trig_forced"] == 1 and r["takeovers"] == 1
    k = r["triggers"][0][0]
    assert abs(k * DT - 3.0) < DT + 1e-9
    assert r["authority"][k:k + int(round(1.0 / DT))] == ["human"] * int(round(1.0 / DT))
    assert r["authority"].count("human") == pytest.approx(int(round(1.0 / DT)), abs=1)


def test_todo6_deterministic():
    a = run_episode(make_episode(7), 0.4)
    b = run_episode(make_episode(7), 0.4)
    assert a["authority"] == b["authority"] and a["triggers"] == b["triggers"]


# ----------------------------------------------------------------------------- TODO 7 · hand-back
class FakeVLM:
    def __init__(self):
        self.restarts = 0

    def restart(self):
        self.restarts += 1


def test_todo7_hand_back_modes():
    vlm, old = FakeVLM(), prop("LEFT", 2)
    assert hand_back(vlm, "resume", old) == (old, False) and vlm.restarts == 0
    assert hand_back(vlm, "replan", old) == (None, True) and vlm.restarts == 1
    with pytest.raises(ValueError):
        hand_back(vlm, "teleport", old)


def test_todo7_replan_waits_for_fresh_proposal():
    rs = run_episode(make_episode(8), 0.4, handback="resume")
    rp = run_episode(make_episode(8), 0.4, handback="replan")
    assert rp["handbacks"] <= sum(e["adopted"] for e in rp["log"])
    assert rp["takeovers"] >= 1 and rs["takeovers"] >= 1


# ----------------------------------------------------------------------------- TODO 8 · segments
def test_todo8_segments():
    assert takeover_segments(["policy", "human", "human", "policy", "human"]) == [(1, 3), (4, 5)]
    assert takeover_segments(["human"] * 3) == [(0, 3)]
    assert takeover_segments(["policy", "fallback"]) == []
    assert takeover_segments([]) == []


# ----------------------------------------------------------------------------- TODO 9 · frames
def test_todo9_frames():
    auth = ["policy", "human", "human", "policy", "human"]
    ctrl = [(0.0, 1.0), (0.1, -2.0), (0.0, 0.0), (0.0, 0.5), (-0.1, 0.0)]
    f = authority_frames(auth, ctrl)
    assert [x["frame_index"] for x in f] == [0, 1, 2, 3, 4]
    assert [x["timestamp"] for x in f] == [0.0, 0.05, 0.1, 0.15, 0.2]
    assert [x["is_takeover"] for x in f] == [False, True, True, False, True]
    assert [x["segment_id"] for x in f] == [-1, 0, 0, -1, 1]
    assert f[1]["action"] == [0.1, -2.0] and all(isinstance(v, float) for v in f[1]["action"])
    assert f[0]["authority"] == "policy"
    assert authority_frames(["human"], [(0, 0)], dt=0.1)[0]["timestamp"] == 0.0


# ----------------------------------------------------------------------------- TODO 10 · jerk
def test_todo10_switch_jerk():
    auth = ["policy"] * 10 + ["human"] * 10
    jerk = [1.0] * 20
    jerk[10] = 9.0
    jerk[0] = 5.0
    out = switch_jerk(jerk, auth, window=0.1)                                   # 2 steps each side of step 10
    assert out == {"switches": 1, "peak_switch": 9.0, "peak_other": 5.0}
    jerk[12], jerk[13] = 7.0, 8.0                                               # 12 is near, 13 is not
    out = switch_jerk(jerk, auth, window=0.1)
    assert out["peak_switch"] == 9.0 and out["peak_other"] == 8.0
    assert switch_jerk([1.0] * 5, ["policy"] * 5) == {"switches": 0, "peak_switch": 0.0, "peak_other": 1.0}
    assert switch_jerk([2.0] * 3, ["policy"] * 5 + ["human"])["switches"] == 1  # jerk shorter: only j < 3


# ----------------------------------------------------------------------------- bonus
def test_bonus_fallback_plan_passes_contract():
    ep = make_episode(9)
    fb = bonus(fallback_plan, ep, prop("LEFT", 2))
    assert fb["action"] == "SLOW" and fb["target_lane"] == ep.lane_now() and check_proposal(fb)
    assert fb["t_obs"] == pytest.approx(ep.t)


def test_bonus_fallback_in_loop():
    bonus(fallback_plan, make_episode(9), prop())
    r = run_episode(make_episode(10), math.inf, fallback=True)
    assert r["trig_guard"] == 0 and r["fallbacks"] >= 1
    assert set(r["authority"]) <= {"policy", "fallback"}


def test_bonus_blend_switch():
    assert bonus(blend_switch, (0.0, 0.0), (1.0, -2.0), 1, 4) == pytest.approx((0.25, -0.5))
    assert blend_switch((0.0, 0.0), (1.0, -2.0), 4, 4) == pytest.approx((1.0, -2.0))


def test_bonus_pre_window_labels():
    auth = ["policy"] * 10 + ["human"] * 3 + ["policy"] * 2 + ["human"]
    lab = bonus(pre_window_labels, auth, 0.1)
    assert [i for i, x in enumerate(lab) if x] == [8, 9, 13, 14]
    assert pre_window_labels(["human"] * 3, 1.0) == [False] * 3
