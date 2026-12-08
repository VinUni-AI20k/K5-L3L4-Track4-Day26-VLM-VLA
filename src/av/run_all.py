"""Run the Day 26 AV-branch experiments and write ``results.json`` + ``results/*.csv`` (given, you do not edit this
file). Everything runs on a laptop CPU on AV-SIM's ``drive_course`` (vendored in ``avsim/``); nothing to download.

Every command takes ``--mssv`` (your student id); your seeds come from it.

    python run_all.py check              --mssv 2xxxxxxx   environment + which TODOs already run
    python run_all.py predict A "..."    --mssv 2xxxxxxx   write your prediction BEFORE experiment A (also B, C, E)
    python run_all.py tau                --mssv 2xxxxxxx   A: uncertainty gate tau (default guard on)
    python run_all.py guard              --mssv 2xxxxxxx   B: guard designs, uncertainty gate off  [--fallback: bonus]
    python run_all.py stale              --mssv 2xxxxxxx   C: planner latency x age gate
    python run_all.py handback           --mssv 2xxxxxxx   E: forced takeover, resume vs replan, + frames.csv export
    python run_all.py window             --mssv 2xxxxxxx   D (bonus): pre-takeover window labels vs faulty frames
    python run_all.py jerk               --mssv 2xxxxxxx   F (bonus): jerk at authority switches, blend on/off
    python run_all.py all                --mssv 2xxxxxxx   tau + guard + stale + handback   [--bonus: + D, F]

Tuned experiments (A, B) pick a setting on your 5 TUNING seeds (``experiments.choose``) and report only that setting
on your 5 EVAL seeds. Comparisons (C, E) run every condition on both splits. An experiment refuses to run until its
prediction exists, and a prediction cannot be changed once its experiment has results. Every run is appended to
``results/runs.csv``.

What is simulated (say so in your report): System 2 is a toy proposer that reads the true traffic and injects faults,
not a vision-language model; the "human" is a scripted careful driver; scripted traffic never reacts to the ego car;
perception is AV-SIM's noisy object list, not a camera pipeline; latency is a set parameter, not measured.
"""
from __future__ import annotations

import argparse
import csv
import datetime as _dt
import hashlib
import json
import math
import os
import re
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

from avsim.seeds import student_seed  # noqa: E402

RESULTS = HERE / "results.json"
RES_DIR = HERE / "results"
CODE = "CS11"
DAY = 26
LAB = "day26-av"
N_TUNE, N_EVAL = 5, 5
MIN_PREDICTION_CHARS = 40
SECTIONS = {"A": "tau", "B": "guard", "C": "stale", "E": "handback"}
BONUS = ("window", "jerk")

_EP = ["seed", "status", "success", "collision", "time_to_complete", "min_gap", "jerk_max", "progress_frac",
       "takeovers", "trig_uncertainty", "trig_guard", "trig_forced", "faults_run", "proposals", "handbacks",
       "rejects_after_handback", "fallbacks", "takeover_frac", "r_contract", "r_stale", "r_no_lane",
       "r_lane_occupied", "r_ttc", "n_segments", "steps"]
CSV_COLS = {
    "tau": ["split", "tau", "fault_rate", "latency"] + _EP,
    "guard": ["split", "guard", "fallback", "tau"] + _EP,
    "stale": ["split", "latency", "gate", "tau"] + _EP,
    "handback": ["split", "force", "handback", "tau"] + _EP,
    "frames": ["frame_index", "timestamp", "authority", "is_takeover", "segment_id", "steer", "accel"],
    "window": ["seed", "window", "labelled", "fault_frames", "precision", "recall", "takeovers", "status"],
    "jerk": ["blend_s", "tau", "jerk_switch", "jerk_other", "n_switch"] + _EP,
}


# ------------------------------------------------------------------------------------------------ helpers
def now() -> str:
    return _dt.datetime.now().astimezone().isoformat(timespec="seconds")


def clean(x):
    """JSON-safe copy: numpy scalars -> Python, per-step traces dropped, NaN/inf -> None."""
    if isinstance(x, dict):
        return {k: clean(v) for k, v in x.items() if k not in ("authority", "log", "controls", "jerk", "triggers")}
    if isinstance(x, (list, tuple)):
        return [clean(v) for v in x]
    if isinstance(x, np.generic):
        x = x.item()
    if isinstance(x, float) and not math.isfinite(x):
        return None
    return x


def check_mssv(mssv: str) -> str:
    mssv = str(mssv).strip()
    if not re.fullmatch(r"[A-Za-z0-9]{4,20}", mssv):
        sys.exit(f"--mssv phải là MSSV của bạn (chỉ chữ và số), nhận được {mssv!r}")
    return mssv


def seeds_for(mssv: str) -> dict:
    """Seeds are reduced to 31 bits so every numpy generator accepts them."""
    f = lambda tag: int(student_seed(DAY, f"{mssv}-{tag}", CODE) % (2 ** 31 - 1))  # noqa: E731
    return {"tuning": [f(f"T{i}") for i in range(N_TUNE)], "eval": [f(f"E{i}") for i in range(N_EVAL)]}


def load(mssv: str) -> dict:
    if RESULTS.exists():
        res = json.loads(RESULTS.read_text(encoding="utf-8"))
        if res.get("mssv") != mssv:
            sys.exit(f"results.json là của MSSV {res.get('mssv')!r}, không phải {mssv!r}. "
                     "Mỗi repo chỉ chạy bằng MSSV của chính bạn.")
        return res
    return {"lab": LAB, "mssv": mssv, "code": CODE, "seeds": seeds_for(mssv), "predictions": {}}


def save(res: dict) -> None:
    """Top-level keys are sections (one of them is called "jerk"), so only their contents go through clean()."""
    RESULTS.write_text(json.dumps({k: clean(v) for k, v in res.items()}, indent=1, ensure_ascii=False),
                       encoding="utf-8")


def _fmt(v):
    if isinstance(v, (bool, np.bool_)):
        return int(v)
    if isinstance(v, (float, np.floating)):
        return "" if not math.isfinite(float(v)) else f"{float(v):.6g}"
    return "" if v is None else v


def write_csv(name: str, rows: list) -> None:
    RES_DIR.mkdir(exist_ok=True)
    cols = CSV_COLS[name]
    with open(RES_DIR / f"{name}.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(cols)
        for r in rows:
            w.writerow([_fmt(r.get(c, "")) for c in cols])


def git_commit() -> str:
    try:
        return subprocess.run(["git", "rev-parse", "--short", "HEAD"], cwd=HERE, capture_output=True, text=True,
                              timeout=5).stdout.strip()
    except Exception:  # git missing or not a repo yet
        return ""


def sha12(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()[:12]


def solution_sha() -> str:
    """Fingerprint of the code that produced a result (verify compares it with the current file)."""
    return sha12((HERE / "av_lab" / "solution.py").read_text(encoding="utf-8"))


RUNS_COLS = ["time", "command", "commit", "solution_sha", "outcome"]


def log_run(command: str, outcome: str) -> None:
    RES_DIR.mkdir(exist_ok=True)
    path = RES_DIR / "runs.csv"
    new = not path.exists()
    with open(path, "a", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        if new:
            w.writerow(RUNS_COLS)
        w.writerow([now(), command, git_commit(), solution_sha(), outcome])


def stamp(res: dict, section: str, exp: str | None = None) -> dict:
    """Bookkeeping stored with every result: time, code fingerprint, attempt number, hash of the prediction."""
    out = {"time": now(), "solution_sha": solution_sha(), "attempt": res.get(section, {}).get("attempt", 0) + 1}
    if exp:
        out["prediction_sha"] = sha12(res["predictions"][exp]["text"])
    return out


def need_prediction(res: dict, exp: str) -> None:
    if exp not in res.get("predictions", {}):
        sys.exit(f"Chưa có dự đoán cho thí nghiệm {exp}. Ghi trước khi chạy:\n"
                 f'  python run_all.py predict {exp} "Mình đoán ... vì ..." --mssv {res["mssv"]}')


def _mean(rs, k):
    v = [r[k] for r in rs if r.get(k) is not None]
    return float(np.mean(v)) if v else None


def summarize(rows, by):
    """One line per setting: goal / collision / timeout counts, human load (takeovers per run, share of steps the
    human drove), triggers, guard reasons, faulty proposals that ran, smallest gap to another car."""
    groups = {}
    for r in rows:
        groups.setdefault(tuple(r[k] for k in by), []).append(r)
    out = []
    for key in sorted(groups, key=lambda t: tuple((x is None, str(type(x)), x if x is not None else 0) for x in t)):
        rs = groups[key]
        gaps = [r["min_gap"] for r in rs if r.get("min_gap") is not None]
        out.append({**dict(zip(by, key)), "n": len(rs), "success": int(sum(bool(r["success"]) for r in rs)),
                    "collision": int(sum(bool(r["collision"]) for r in rs)),
                    "timeout": int(sum(r["status"] == "timeout" for r in rs)),
                    "off_road": int(sum(r["status"] == "off_road" for r in rs)),
                    "invalid": int(sum(r["status"] == "invalid" for r in rs)),
                    **{f"{k}_mean": _mean(rs, k) for k in
                       ("takeovers", "trig_uncertainty", "trig_guard", "faults_run", "takeover_frac",
                        "rejects_after_handback", "r_stale", "r_lane_occupied", "r_ttc", "r_contract",
                        "fallbacks", "time_to_complete")},
                    "min_gap_min": float(min(gaps)) if gaps else None})
    return out


def _f(x, nd=2):
    return "–" if x is None else f"{x:.{nd}f}"


def _tau(t):
    return "inf" if t is None or (isinstance(t, float) and math.isinf(t)) else f"{t:g}"


def _print_summary(title, summary, by):
    print(title)
    print("  " + " · ".join(by) + " | tới đích/n · va chạm · timeout · takeover/lần (uncert/guard) · % bước người lái"
                                  " · đề xuất lỗi đã chạy · khe hở min (m)")
    for s in summary:
        name = "  ".join(f"{k}={_tau(s[k]) if k == 'tau' else s[k]}" for k in by)
        print(f"  {name:<30} {s['success']}/{s['n']}  va chạm {s['collision']}  timeout {s['timeout']}  "
              f"tk {_f(s['takeovers_mean'])} ({_f(s['trig_uncertainty_mean'])}/{_f(s['trig_guard_mean'])})  "
              f"người {_f(100 * (s['takeover_frac_mean'] or 0), 0)}%  lọt {_f(s['faults_run_mean'])}  "
              f"hở {_f(s['min_gap_min'], 1)}" + (f"  [invalid {s['invalid']}]" if s["invalid"] else ""))


def _split(rows, name):
    return [dict(clean(r), split=name) for r in rows]


# ------------------------------------------------------------------------------------------------ experiments
def run_tau_exp(seeds):
    from av_lab.experiments import choose, tau_sweep  # noqa: PLC0415
    raw, info = tau_sweep(seeds["tuning"])
    chosen = choose(raw)[()]                      # choose on raw rows: tau = inf must stay a number here
    ev, _ = tau_sweep(seeds["eval"], taus=(chosen["tau"],))
    return clean(chosen), clean(info), _split(raw, "tuning"), _split(ev, "eval")


def run_guard_exp(seeds, fallback=False):
    from av_lab.experiments import GUARDS, choose, guard_sweep  # noqa: PLC0415
    raw = guard_sweep(seeds["tuning"])
    chosen = choose(raw, ("guard",))[()]
    pick = [g for g in GUARDS if g[0] == chosen["guard"]]
    ev = _split(guard_sweep(seeds["eval"], pick), "eval")
    extra = _split(guard_sweep(seeds["tuning"], fallback=True), "tuning") if fallback else []
    return chosen, _split(raw, "tuning"), ev, extra


def run_stale_exp(seeds):
    from av_lab.experiments import stale_grid  # noqa: PLC0415
    return _split(stale_grid(seeds["tuning"]), "tuning") + _split(stale_grid(seeds["eval"]), "eval")


def run_handback_exp(seeds):
    from av_lab.experiments import frames_of, handback  # noqa: PLC0415
    rows = _split(handback(seeds["tuning"]), "tuning") + _split(handback(seeds["eval"]), "eval")
    frames = frames_of(seeds["tuning"][0])
    for f in frames:                               # one CSV column per control channel
        steer, accel = f.get("action", (None, None))
        f["steer"], f["accel"] = steer, accel
    return rows, frames


def run_window_exp(seeds):
    from av_lab.experiments import window  # noqa: PLC0415
    return [clean(r) for r in window(seeds["tuning"])]


def run_jerk_exp(seeds):
    from av_lab.experiments import jerk  # noqa: PLC0415
    return [clean(r) for r in jerk(seeds["tuning"])]


HB_BY = ("force", "handback")


# ------------------------------------------------------------------------------------------------ commands
def cmd_check(a):
    print(f"python {sys.version.split()[0]} · numpy {np.__version__}")
    from av_lab import solution as S  # noqa: PLC0415
    from av_lab.world import make_episode  # noqa: PLC0415
    ep = make_episode(1)
    prop = {"action": "LEFT", "samples": ["LEFT"] * 4 + ["KEEP"], "target_lane": 2, "t_obs": 0.0, "t_ready": 0.5}
    case = ep.case(prop, ep.tracks())
    probes = {
        "TODO 1 check_proposal": lambda: S.check_proposal(prop),
        "TODO 2 vote_uncertainty": lambda: S.vote_uncertainty(prop["samples"]),
        "TODO 3 ttc": lambda: S.ttc(20.0, 22.0, 15.0),
        "TODO 4 claim_reasons": lambda: S.claim_reasons(case),
        "TODO 5 guard": lambda: S.guard(case),
        "TODO 6 run_episode": lambda: S.run_episode(make_episode(1), 0.4),
        "TODO 7 hand_back": lambda: S.hand_back(make_episode(1).vlm, "replan", prop),
        "TODO 8 takeover_segments": lambda: S.takeover_segments(["policy", "human", "human", "policy"]),
        "TODO 9 authority_frames": lambda: S.authority_frames(["policy", "human"], [(0.0, 0.0), (0.1, -1.0)]),
        "TODO 10 switch_jerk": lambda: S.switch_jerk([0.0] * 7, ["policy"] * 5 + ["human"] * 5),
        "BONUS fallback_plan": lambda: S.fallback_plan(make_episode(1), prop),
        "BONUS blend_switch": lambda: S.blend_switch((0.0, 0.0), (0.1, -1.0), 1, 10),
        "BONUS pre_window_labels": lambda: S.pre_window_labels(["policy"] * 30 + ["human"] * 5, 0.5),
    }
    for name, fn in probes.items():
        try:
            fn()
            print(f"  [ok]   {name}")
        except NotImplementedError:
            print(f"  [todo] {name}")
        except Exception as e:  # noqa: BLE001  -- report, do not crash the checker
            print(f"  [lỗi]  {name}: {type(e).__name__}: {e}")
    if a.mssv:
        s = seeds_for(check_mssv(a.mssv))
        print(f"seed của {a.mssv}: tuning {s['tuning']}\n  eval {s['eval']}")
    print("Chạy test: python -m pytest -q")


def cmd_predict(a):
    mssv = check_mssv(a.mssv)
    res = load(mssv)
    exp = a.experiment.upper()
    if SECTIONS[exp] in res:
        sys.exit(f"Thí nghiệm {exp} đã có kết quả, không sửa dự đoán sau khi thấy số. "
                 "Ghi nhận xét mới vào báo cáo thay vì sửa dự đoán.")
    text = " ".join(a.text).strip()
    if len(text) < MIN_PREDICTION_CHARS:
        sys.exit(f"Dự đoán quá ngắn ({len(text)} ký tự, cần >= {MIN_PREDICTION_CHARS}). "
                 "Ghi rõ điều bạn đoán, theo metric nào, ở điều kiện nào (tau, guard, latency, chế độ hand-back), "
                 "và vì sao.")
    res["predictions"][exp] = {"text": text, "time": now()}
    save(res)
    log_run(f"predict {exp}", f"{len(text)} ký tự")
    print(f"Đã ghi dự đoán {exp} lúc {res['predictions'][exp]['time']}.")


def cmd_tau(a):
    res = load(check_mssv(a.mssv))
    need_prediction(res, "A")
    t0 = time.time()
    chosen, info, tuning, ev = run_tau_exp(res["seeds"])
    res["tau"] = {**stamp(res, "tau", "A"), "chosen": chosen, "info": info,
                  "summary_tuning": summarize(tuning, ("tau",)), "summary_eval": summarize(ev, ("tau",)),
                  "rows": tuning + ev}
    save(res)
    write_csv("tau", tuning + ev)
    e = res["tau"]["summary_eval"][0]
    log_run("tau", f"lần {res['tau']['attempt']}, chọn tau {_tau(chosen['tau'])}, eval {e['success']}/{e['n']}, "
                   f"{time.time() - t0:.0f} s")
    _print_summary(f"\nTN A · cổng bất định tau, guard mặc định bật, tỉ lệ đề xuất lỗi 0.25, {N_TUNE} seed tuning",
                   res["tau"]["summary_tuning"], ("tau",))
    print(f"AUROC của vote_uncertainty (tau = inf, {info['n_proposals']} đề xuất): tất cả lỗi {_f(info['auroc'])} · "
          f"chỉ 'unsure' {_f(info['auroc_unsure'])} ({info['n_unsure']}) · chỉ 'confident' "
          f"{_f(info['auroc_confident'])} ({info['n_confident']})")
    print(f"Chọn trên tuning (tới đích, rồi ít va chạm, rồi ít takeover): tau={_tau(chosen['tau'])} → eval "
          f"{e['success']}/{e['n']}, va chạm {e['collision']}, takeover/lần {_f(e['takeovers_mean'])}")


def cmd_guard(a):
    res = load(check_mssv(a.mssv))
    need_prediction(res, "B")
    t0 = time.time()
    chosen, tuning, ev, extra = run_guard_exp(res["seeds"], a.fallback)
    out = {**stamp(res, "guard", "B"), "fallback": bool(a.fallback), "chosen": chosen,
           "summary_tuning": summarize(tuning, ("guard",)), "summary_eval": summarize(ev, ("guard",)),
           "rows": tuning + ev}
    if a.fallback:
        out["summary_fallback"] = summarize(extra, ("guard",))
        out["fallback_rows"] = extra
    res["guard"] = out
    save(res)
    write_csv("guard", tuning + ev + extra)
    e = out["summary_eval"][0]
    log_run("guard" + (" --fallback" if a.fallback else ""),
            f"lần {out['attempt']}, chọn {chosen['guard']}, eval {e['success']}/{e['n']}, {time.time() - t0:.0f} s")
    _print_summary(f"\nTN B · thiết kế guard, tắt cổng bất định (tau = inf), {N_TUNE} seed tuning",
                   out["summary_tuning"], ("guard",))
    print(f"Chọn trên tuning: {chosen['guard']} → eval {e['success']}/{e['n']}, va chạm {e['collision']}, "
          f"takeover/lần {_f(e['takeovers_mean'])}")
    if a.fallback:
        _print_summary("Bonus · fallback_plan (giảm tốc trong làn) thay takeover khi guard từ chối (seed tuning)",
                       out["summary_fallback"], ("guard",))


def cmd_stale(a):
    res = load(check_mssv(a.mssv))
    need_prediction(res, "C")
    t0 = time.time()
    rows = run_stale_exp(res["seeds"])
    tuning, ev = [r for r in rows if r["split"] == "tuning"], [r for r in rows if r["split"] == "eval"]
    by = ("latency", "gate")
    res["stale"] = {**stamp(res, "stale", "C"), "summary_tuning": summarize(tuning, by),
                    "summary_eval": summarize(ev, by), "rows": rows}
    save(res)
    write_csv("stale", rows)
    log_run("stale", f"lần {res['stale']['attempt']}, {time.time() - t0:.0f} s")
    for split, key in (("tuning", "summary_tuning"), ("eval", "summary_eval")):
        _print_summary(f"\nTN C · {split}: độ trễ planner x cổng tuổi (stale {1.5} s), tau 0.4",
                       res["stale"][key], by)


def cmd_handback(a):
    res = load(check_mssv(a.mssv))
    need_prediction(res, "E")
    t0 = time.time()
    rows, frames = run_handback_exp(res["seeds"])
    tuning, ev = [r for r in rows if r["split"] == "tuning"], [r for r in rows if r["split"] == "eval"]
    n_take = sum(1 for f in frames if f.get("is_takeover"))
    res["handback"] = {**stamp(res, "handback", "E"), "summary_tuning": summarize(tuning, HB_BY),
                       "summary_eval": summarize(ev, HB_BY), "rows": rows,
                       "frames": {"seed": res["seeds"]["tuning"][0], "n": len(frames), "takeover_frames": n_take,
                                  "segments": len({f.get("segment_id") for f in frames if f.get("is_takeover")})}}
    save(res)
    write_csv("handback", rows)
    write_csv("frames", frames)
    log_run("handback", f"lần {res['handback']['attempt']}, {sum(r['success'] for r in ev)}/{len(ev)} eval tới đích, "
                        f"{time.time() - t0:.0f} s")
    for split, key in (("tuning", "summary_tuning"), ("eval", "summary_eval")):
        _print_summary(f"\nTN E · {split}: takeover ép 2 s lúc bận (cut-in) / lúc vắng (t = 2 s), resume vs replan; "
                       "force=none là đối chứng (tau 0.4)", res["handback"][key], HB_BY)
    print(f"Đã ghi results/frames.csv: {len(frames)} khung, {n_take} khung takeover, "
          f"{res['handback']['frames']['segments']} đoạn (seed tuning đầu, busy + replan).")


def cmd_window(a):
    res = load(check_mssv(a.mssv))
    rows = run_window_exp(res["seeds"])
    summ = []
    for w in sorted({r["window"] for r in rows}):
        rs = [r for r in rows if r["window"] == w]
        summ.append({"window": w, "precision_mean": _mean(rs, "precision"), "recall_mean": _mean(rs, "recall")})
    res["window"] = {**stamp(res, "window"), "summary": summ, "rows": rows}
    save(res)
    write_csv("window", rows)
    log_run("window", " ".join(f"W{s['window']:g}:P{_f(s['precision_mean'])}/R{_f(s['recall_mean'])}" for s in summ))
    print("\nTN D (bonus) · nhãn 'cửa sổ W giây trước takeover' so với khung đang chạy đề xuất lỗi (seed tuning)")
    for s in summ:
        print(f"  W={s['window']:g} s  precision {_f(s['precision_mean'])}  recall {_f(s['recall_mean'])}")


def cmd_jerk(a):
    res = load(check_mssv(a.mssv))
    rows = run_jerk_exp(res["seeds"])
    summ = []
    for b in sorted({r["blend_s"] for r in rows}):
        rs = [r for r in rows if r["blend_s"] == b]
        summ.append({"blend_s": b, "jerk_switch_mean": _mean(rs, "jerk_switch"),
                     "jerk_other_mean": _mean(rs, "jerk_other"), "n_switch": int(sum(r["n_switch"] for r in rs)),
                     "collision": int(sum(bool(r["collision"]) for r in rs))})
    res["jerk"] = {**stamp(res, "jerk"), "summary": summ, "rows": rows}
    save(res)
    write_csv("jerk", rows)
    log_run("jerk", " ".join(f"blend{s['blend_s']:g}:{_f(s['jerk_switch_mean'])}" for s in summ))
    print(f"\nTN F (bonus) · jerk lớn nhất (m/s^3) quanh lúc đổi quyền vs phần còn lại, {len(rows) // 2} seed tuning:")
    for s in summ:
        print(f"  blend {s['blend_s']:g} s  lúc đổi quyền {_f(s['jerk_switch_mean'])} ({s['n_switch']} lần) · "
              f"còn lại {_f(s['jerk_other_mean'])} · va chạm {s['collision']}")


def cmd_all(a):
    for fn in (cmd_tau, cmd_guard, cmd_stale, cmd_handback):
        fn(a)
    if a.bonus:
        for fn in (cmd_window, cmd_jerk):
            fn(a)


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)

    def add(name, fn, mssv_required=True):
        q = sub.add_parser(name)
        q.add_argument("--mssv", required=mssv_required)
        q.set_defaults(fn=fn, fallback=False, bonus=False)
        return q

    add("check", cmd_check, mssv_required=False)
    q = add("predict", cmd_predict)
    q.add_argument("experiment", choices=[*SECTIONS, *(k.lower() for k in SECTIONS)])
    q.add_argument("text", nargs="+")
    add("tau", cmd_tau)
    add("guard", cmd_guard).add_argument("--fallback", action="store_true",
                                         help="bonus: also run with fallback_plan instead of a takeover")
    add("stale", cmd_stale)
    add("handback", cmd_handback)
    add("window", cmd_window)
    add("jerk", cmd_jerk)
    q = add("all", cmd_all)
    for flag in ("--fallback", "--bonus"):
        q.add_argument(flag, action="store_true")
    a = p.parse_args(argv)
    a.fn(a)


if __name__ == "__main__":
    if os.name == "nt":
        sys.stdout.reconfigure(encoding="utf-8")
        sys.stderr.reconfigure(encoding="utf-8")
    main()
