"""Run the Day 26 Robot-branch experiments and write ``results.json`` + ``results/*.csv`` (given, you do not edit
this file). Everything runs on a laptop CPU; no GPU. Only experiment C needs one download: the Franka Panda model
from MuJoCo Menagerie (about 33 MB, pinned commit, checked by hash), fetched once by ``fetch-models``.

Every command takes ``--mssv`` (your student id); your seeds come from it.

    python run_all.py check              --mssv 2xxxxxxx   environment + which TODOs already run
    python run_all.py fetch-models                         download the Panda model once (needs internet)
    python run_all.py predict A "..."    --mssv 2xxxxxxx   write your prediction BEFORE experiment A (also B, C, E)
    python run_all.py tau                --mssv 2xxxxxxx   A: uncertainty threshold tau (guard on)
    python run_all.py margin             --mssv 2xxxxxxx   B: guard margin, uncertainty off   [--repair: bonus]
    python run_all.py arm                --mssv 2xxxxxxx   C: Franka arm guard designs + C2 hand-back after a moved cube
    python run_all.py handback           --mssv 2xxxxxxx   E: 2-D hand-back, goal moves     [--operator: bonus]
    python run_all.py ensemble           --mssv 2xxxxxxx   D (bonus): learned ensemble, K samples vs ACC, AUROC
    python run_all.py jerk               --mssv 2xxxxxxx   F (bonus): jerk at authority switches
    python run_all.py latency            --mssv 2xxxxxxx   G (bonus): latency from measured cost
    python run_all.py all                --mssv 2xxxxxxx   tau + margin + arm + handback   [--bonus: + D, F, G]

Tuned experiments (A, B, C) pick a setting on your 5 TUNING seeds (``experiments.choose``) and report only that
setting on your 5 EVAL seeds. Comparisons (C2, E) run every condition on both splits. An experiment refuses to run
until its prediction exists, and a prediction cannot be changed once its experiment has results. Every run is
appended to ``results/runs.csv``.

What is simulated (say so in your report): the policy is a toy sampler / a small learned regressor, not a VLA; the
arm's camera detector is colour thresholding on a clean render; the takeover "operator" is a script; latency is
derived from measured CPU cost or a reported figure, not measured on a robot.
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

from robot_lab.world import student_seed  # noqa: E402

RESULTS = HERE / "results.json"
RES_DIR = HERE / "results"
CODE = "CS11"
DAY = 26
LAB = "day26-robot"
N_TUNE, N_EVAL = 5, 5
MIN_PREDICTION_CHARS = 40
SECTIONS = {"A": "tau", "B": "margin", "C": "arm", "E": "handback"}
BONUS = ("ensemble", "jerk", "latency")

_EP = ["seed", "status", "success", "collision", "reported_status", "n_chunks", "takeovers", "trig_uncertainty",
       "trig_guard", "faults_run", "samples_drawn", "handbacks", "steps", "n_segments", "min_clearance"]
CSV_COLS = {
    "tau": ["split", "tau", "margin", "fault_rate"] + _EP,
    "margin": ["split", "margin", "repair", "tau", "fault_rate"] + _EP,
    "arm": ["split", "setting", "tau", "guard", "hand_r", "seed", "status", "success", "collision", "n_chunks",
            "takeovers", "trig_uncertainty", "trig_guard", "faults_run", "post_seen", "cube_err_cm", "min_clearance",
            "steps"],
    "arm_handback": ["split", "handback", "move_cm", "tau", "seed", "status", "success", "collision", "paused",
                     "replanned", "replan_backoff", "replan_detour", "replan_path_hits_post", "replan_fail",
                     "cube_err_cm", "takeovers", "steps"],
    "handback": ["split", "handback", "move", "moved", "operator", "tau", "margin"] + _EP,
    "ensemble": ["uncert", "tau", "n_exec"] + _EP,
    "jerk": ["tau", "n_exec", "jerk_switch", "jerk_boundary", "n_switch", "n_boundary"] + _EP,
    "latency": ["profile", "latency_ms", "latency", "n_exec", "tau"] + _EP,
}


# ------------------------------------------------------------------------------------------------ helpers
def now() -> str:
    return _dt.datetime.now().astimezone().isoformat(timespec="seconds")


def clean(x):
    """JSON-safe copy: numpy scalars -> Python, trajectories dropped, NaN/inf -> None."""
    if isinstance(x, dict):
        return {k: clean(v) for k, v in x.items() if k not in ("path", "authority", "log", "segments")}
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
    return {"tuning": [student_seed(DAY, f"{mssv}-T{i}", CODE) for i in range(N_TUNE)],
            "eval": [student_seed(DAY, f"{mssv}-E{i}", CODE) for i in range(N_EVAL)]}


def load(mssv: str) -> dict:
    if RESULTS.exists():
        res = json.loads(RESULTS.read_text(encoding="utf-8"))
        if res.get("mssv") != mssv:
            sys.exit(f"results.json là của MSSV {res.get('mssv')!r}, không phải {mssv!r}. "
                     "Mỗi repo chỉ chạy bằng MSSV của chính bạn.")
        return res
    return {"lab": LAB, "mssv": mssv, "code": CODE, "seeds": seeds_for(mssv), "predictions": {}}


def save(res: dict) -> None:
    RESULTS.write_text(json.dumps(clean(res), indent=1, ensure_ascii=False), encoding="utf-8")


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
    return sha12((HERE / "robot_lab" / "solution.py").read_text(encoding="utf-8"))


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
    """One line per setting: counts of success / collision / timeout, operator load (takeovers per run), triggers,
    faults that ran, smallest clearance, and how often YOUR reported status disagreed with the judged one."""
    groups = {}
    for r in rows:
        groups.setdefault(tuple(r[k] for k in by), []).append(r)
    out = []
    for key in sorted(groups, key=lambda t: tuple((x is None, str(type(x)), x if x is not None else 0) for x in t)):
        rs = groups[key]
        clear = [r["min_clearance"] for r in rs if r.get("min_clearance") is not None]
        out.append({**dict(zip(by, key)), "n": len(rs), "success": int(sum(bool(r["success"]) for r in rs)),
                    "collision": int(sum(bool(r["collision"]) for r in rs)),
                    "timeout": int(sum(r["status"] == "timeout" for r in rs)),
                    "takeovers_mean": _mean(rs, "takeovers"), "trig_uncertainty_mean": _mean(rs, "trig_uncertainty"),
                    "trig_guard_mean": _mean(rs, "trig_guard"), "faults_run_mean": _mean(rs, "faults_run"),
                    "steps_mean": _mean(rs, "steps"),
                    "min_clearance_min": float(min(clear)) if clear else None,
                    "status_mismatch": int(sum("reported_status" in r and r["reported_status"] != r["status"]
                                               for r in rs))})
    return out


def _f(x, nd=2):
    return "–" if x is None else f"{x:.{nd}f}"


def _tau(t):
    return "inf" if t is None or (isinstance(t, float) and math.isinf(t)) else f"{t:g}"


def _print_summary(title, summary, by):
    print(title)
    print("  " + " · ".join(by) + " | tới đích/n · va chạm · timeout · takeover/lần · lý do (uncert/guard) · lỗi lọt · "
                                  "khoảng hở min")
    for s in summary:
        name = "  ".join(f"{k}={_tau(s[k]) if k == 'tau' else s[k]}" for k in by)
        print(f"  {name:<34} {s['success']}/{s['n']}  va chạm {s['collision']}  timeout {s['timeout']}  "
              f"tk {_f(s['takeovers_mean'])}  ({_f(s['trig_uncertainty_mean'])}/{_f(s['trig_guard_mean'])})  "
              f"lọt {_f(s['faults_run_mean'])}  bước {_f(s['steps_mean'], 0)}  hở {_f(s['min_clearance_min'], 3)}"
              + (f"  [status bạn báo sai {s['status_mismatch']}]" if s["status_mismatch"] else ""))


def _split(rows, name):
    return [dict(clean(r), split=name) for r in rows]


# ------------------------------------------------------------------------------------------------ experiments
def run_tau_exp(seeds):
    from robot_lab.experiments import choose, tau_sweep  # noqa: PLC0415
    raw = tau_sweep(seeds["tuning"])
    chosen = choose(raw)[()]                      # choose on raw rows: tau = inf must stay a number here
    ev = _split(tau_sweep(seeds["eval"], taus=(chosen["tau"],)), "eval")
    return clean(chosen), _split(raw, "tuning"), ev


def run_margin_exp(seeds, repair=False):
    from robot_lab.experiments import choose, margin_sweep  # noqa: PLC0415
    raw = margin_sweep(seeds["tuning"])
    chosen = choose(raw, ("margin",))[()]
    tuning = _split(raw, "tuning")
    ev = _split(margin_sweep(seeds["eval"], margins=(chosen["margin"],)), "eval")
    extra = _split(margin_sweep(seeds["tuning"], repair=True), "tuning") if repair else []
    return chosen, tuning, ev, extra


def run_arm_exp(seeds):
    from robot_lab.experiments import ARM_SETTINGS, arm_guard, arm_handback, choose  # noqa: PLC0415
    raw = arm_guard(seeds["tuning"])
    chosen = choose(raw, ("setting",))[()]
    tuning = _split(raw, "tuning")
    pick = [s for s in ARM_SETTINGS if s[0] == chosen["setting"]]
    ev = _split(arm_guard(seeds["eval"], settings=pick), "eval")
    hb = _split(arm_handback(seeds["tuning"]), "tuning") + _split(arm_handback(seeds["eval"]), "eval")
    return chosen, tuning, ev, hb


def run_handback_exp(seeds, operator=False):
    from robot_lab.experiments import handback_2d  # noqa: PLC0415
    return (_split(handback_2d(seeds["tuning"], operator=operator), "tuning")
            + _split(handback_2d(seeds["eval"], operator=operator), "eval"))


def run_ensemble_exp(seeds):
    from robot_lab.experiments import ensemble_acc  # noqa: PLC0415
    rows, info = ensemble_acc(seeds["tuning"])
    return [clean(r) for r in rows], clean(info)


def run_jerk_exp(seeds):
    from robot_lab.experiments import jerk  # noqa: PLC0415
    return [clean(r) for r in jerk(seeds["tuning"])]


def run_latency_exp(seeds):
    from robot_lab.experiments import latency  # noqa: PLC0415
    rows, profiles = latency(seeds["tuning"])
    return [clean(r) for r in rows], clean(profiles)


HB_BY = ("handback", "move", "operator")


# ------------------------------------------------------------------------------------------------ commands
def cmd_check(a):
    print(f"python {sys.version.split()[0]} · numpy {np.__version__}")
    from robot_lab import solution as S  # noqa: PLC0415
    from robot_lab.world import H, make_episode  # noqa: PLC0415
    z = np.full((H, 2), 0.01)
    case = {"start": [0.5, 0.5], "obstacles": [{"center": [0.6, 0.5], "radius": 0.03}], "age_ms": 30.0,
            "action_chunk": z.tolist()}
    probes = {
        "TODO 1 check_contract": lambda: S.check_contract(z),
        "TODO 2 limit_reasons": lambda: S.limit_reasons([0.5, 0.5], z),
        "TODO 3 seg_circle_distance": lambda: S.seg_circle_distance([0, 0], [1, 0], [0.5, 0.2]),
        "TODO 3 swept_collision": lambda: S.swept_collision([0.5, 0.5], z, case["obstacles"]),
        "TODO 4 guard": lambda: S.guard(case),
        "TODO 5 chunk_uncertainty": lambda: S.chunk_uncertainty(np.stack([z, z])),
        "TODO 6 run_episode": lambda: S.run_episode(make_episode(1, 0.3), 0.02),
        "TODO 7 acc_uncertainty": lambda: S.acc_uncertainty(z, 4, z),
        "TODO 8 hand_back": lambda: S.hand_back(make_episode(1, 0.0), "replan", np.zeros(2)),
        "TODO 9 takeover_segments": lambda: S.takeover_segments(["policy", "takeover"], [None, "guard"]),
        "TODO 10 switch_jerk": lambda: S.switch_jerk(np.zeros((9, 2)), ["policy"] * 8),
        "BONUS repair_chunk": lambda: S.repair_chunk([0.5, 0.5], z, case["obstacles"]),
        "BONUS blend_switch": lambda: S.blend_switch(np.zeros(2), z),
    }
    for name, fn in probes.items():
        try:
            fn()
            print(f"  [ok]   {name}")
        except NotImplementedError:
            print(f"  [todo] {name}")
        except Exception as e:  # noqa: BLE001  -- report, do not crash the checker
            print(f"  [lỗi]  {name}: {type(e).__name__}: {e}")
    try:
        from robot_lab import arm_bridge  # noqa: PLC0415, F401
    except (ImportError, OSError) as exc:
        sys.exit(f"  [lỗi]  chưa thể chạy arm: {exc}\n"
                 "Trong môi trường của nhánh Robot, chạy: python -m pip install -r requirements.txt")
    print("  [ok]   đã import được các thư viện của TN C (MuJoCo, Pillow, SciPy)")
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
                 "Ghi rõ điều bạn đoán, theo metric nào, ở điều kiện nào (tau, margin, chế độ hand-back), và vì sao.")
    res["predictions"][exp] = {"text": text, "time": now()}
    save(res)
    log_run(f"predict {exp}", f"{len(text)} ký tự")
    print(f"Đã ghi dự đoán {exp} lúc {res['predictions'][exp]['time']}.")


def cmd_tau(a):
    res = load(check_mssv(a.mssv))
    need_prediction(res, "A")
    t0 = time.time()
    chosen, tuning, ev = run_tau_exp(res["seeds"])
    res["tau"] = {**stamp(res, "tau", "A"), "chosen": chosen, "summary_tuning": summarize(tuning, ("tau",)),
                  "summary_eval": summarize(ev, ("tau",)), "rows": tuning + ev}
    save(res)
    write_csv("tau", tuning + ev)
    e = res["tau"]["summary_eval"][0]
    log_run("tau", f"lần {res['tau']['attempt']}, chọn tau {_tau(chosen['tau'])}, eval {e['success']}/{e['n']}, "
                   f"{time.time() - t0:.0f} s")
    _print_summary(f"\nTN A · ngưỡng bất định tau, guard bật (margin 0.025), tỉ lệ lỗi 0.3, {N_TUNE} seed tuning",
                   res["tau"]["summary_tuning"], ("tau",))
    print(f"Chọn trên tuning (tới đích, rồi ít va chạm, rồi ít takeover): tau={_tau(chosen['tau'])} → eval "
          f"{e['success']}/{e['n']}, va chạm {e['collision']}, takeover/lần {_f(e['takeovers_mean'])}")


def cmd_margin(a):
    res = load(check_mssv(a.mssv))
    need_prediction(res, "B")
    t0 = time.time()
    chosen, tuning, ev, extra = run_margin_exp(res["seeds"], a.repair)
    out = {**stamp(res, "margin", "B"), "repair": bool(a.repair), "chosen": chosen,
           "summary_tuning": summarize(tuning, ("margin",)), "summary_eval": summarize(ev, ("margin",)),
           "rows": tuning + ev}
    if a.repair:
        out["summary_repair"] = summarize(extra, ("margin",))
        out["repair_rows"] = extra
    res["margin"] = out
    save(res)
    write_csv("margin", tuning + ev + extra)
    e = out["summary_eval"][0]
    log_run("margin" + (" --repair" if a.repair else ""),
            f"lần {out['attempt']}, chọn margin {chosen['margin']}, eval {e['success']}/{e['n']}, {time.time() - t0:.0f} s")
    _print_summary(f"\nTN B · margin của guard, tắt trigger bất định (tau = inf), {N_TUNE} seed tuning",
                   out["summary_tuning"], ("margin",))
    print(f"Chọn trên tuning: margin={chosen['margin']} → eval {e['success']}/{e['n']}, va chạm {e['collision']}, "
          f"takeover/lần {_f(e['takeovers_mean'])}")
    if a.repair:
        _print_summary("Bonus · repair_chunk thay takeover khi guard từ chối (seed tuning)", out["summary_repair"],
                       ("margin",))


def cmd_arm(a):
    res = load(check_mssv(a.mssv))
    need_prediction(res, "C")
    t0 = time.time()
    chosen, tuning, ev, hb = run_arm_exp(res["seeds"])
    res["arm"] = {**stamp(res, "arm", "C"), "chosen": chosen, "summary_tuning": summarize(tuning, ("setting",)),
                  "summary_eval": summarize(ev, ("setting",)), "rows": tuning + ev,
                  "handback_summary": summarize(hb, ("split", "handback")), "handback_rows": hb}
    save(res)
    write_csv("arm", tuning + ev)
    write_csv("arm_handback", hb)
    e = res["arm"]["summary_eval"][0]
    log_run("arm", f"lần {res['arm']['attempt']}, chọn {chosen['setting']}, eval {e['success']}/{e['n']}, "
                   f"{time.time() - t0:.0f} s")
    _print_summary(f"\nTN C · tay Franka (MuJoCo, CPU), cột xanh thấy qua camera RGB-D trên cao, {N_TUNE} seed tuning",
                   res["arm"]["summary_tuning"], ("setting",))
    print(f"Chọn trên tuning: {chosen['setting']} → eval {e['success']}/{e['n']} nhấc được khối, va chạm {e['collision']}")
    _print_summary("TN C2 · khối bị dời 4 cm trong lúc operator dừng tay, rồi trao lại quyền (cả tuning và eval)",
                   res["arm"]["handback_summary"], ("split", "handback"))


def cmd_handback(a):
    res = load(check_mssv(a.mssv))
    need_prediction(res, "E")
    t0 = time.time()
    rows = run_handback_exp(res["seeds"], a.operator)
    tuning, ev = [r for r in rows if r["split"] == "tuning"], [r for r in rows if r["split"] == "eval"]
    res["handback"] = {**stamp(res, "handback", "E"), "operator": bool(a.operator),
                       "summary_tuning": summarize(tuning, HB_BY), "summary_eval": summarize(ev, HB_BY), "rows": rows}
    save(res)
    write_csv("handback", rows)
    log_run("handback" + (" --operator" if a.operator else ""),
            f"lần {res['handback']['attempt']}, {sum(r['success'] for r in ev)}/{len(ev)} eval tới đích, "
            f"{time.time() - t0:.0f} s")
    for split, key in (("tuning", "summary_tuning"), ("eval", "summary_eval")):
        _print_summary(f"\nTN E · {split}: đích dời 0.15 trong takeover đầu tiên; resume vs replan; move=False là đối "
                       "chứng (tau 0.02, margin 0.05)", res["handback"][key], HB_BY)


def cmd_ensemble(a):
    res = load(check_mssv(a.mssv))
    t0 = time.time()
    rows, info = run_ensemble_exp(res["seeds"])
    res["ensemble"] = {**stamp(res, "ensemble"), "info": info, "summary": summarize(rows, ("uncert", "tau")),
                       "rows": rows}
    save(res)
    write_csv("ensemble", rows)
    log_run("ensemble", f"AUROC ksample {_f(info['auroc']['ksample'])} acc {_f(info['auroc']['acc'])}, "
                        f"{time.time() - t0:.0f} s")
    _print_summary("\nTN D (bonus) · policy học được (ensemble 5 thành viên), n_exec 4, không tiêm lỗi",
                   res["ensemble"]["summary"], ("uncert", "tau"))
    c = info["cost_ms"]
    print(f"AUROC (tau = inf): K=5 {_f(info['auroc']['ksample'])} · ACC {_f(info['auroc']['acc'])} · tỉ lệ chunk lỗi "
          f"{_f(info['fault_fraction'])} · chi phí đo được: K=5 {_f(c['k5']['median_ms'], 3)} ms, K=1 "
          f"{_f(c['k1']['median_ms'], 3)} ms (trung vị suy luận, CPU này)")


def cmd_jerk(a):
    res = load(check_mssv(a.mssv))
    rows = run_jerk_exp(res["seeds"])
    sw = [r["jerk_switch"] for r in rows if r["jerk_switch"] is not None]
    bd = [r["jerk_boundary"] for r in rows if r["jerk_boundary"] is not None]
    summ = {"switch_mean": float(np.mean(sw)) if sw else None, "boundary_mean": float(np.mean(bd)) if bd else None,
            "n_switch": int(sum(r["n_switch"] for r in rows)), "n_boundary": int(sum(r["n_boundary"] for r in rows))}
    res["jerk"] = {**stamp(res, "jerk"), "summary": summ, "rows": rows}
    save(res)
    write_csv("jerk", rows)
    log_run("jerk", f"switch {_f(summ['switch_mean'], 4)} boundary {_f(summ['boundary_mean'], 4)}")
    print(f"\nTN F (bonus) · jerk lớn nhất quanh mỗi sự kiện, trung bình trên {len(rows)} seed tuning (tau 0.02):\n"
          f"  lúc đổi quyền {_f(summ['switch_mean'], 4)} ({summ['n_switch']} lần) · biên chunk thường "
          f"{_f(summ['boundary_mean'], 4)} ({summ['n_boundary']} lần)")


def cmd_latency(a):
    res = load(check_mssv(a.mssv))
    rows, profiles = run_latency_exp(res["seeds"])
    res["latency"] = {**stamp(res, "latency"), "profiles": profiles,
                      "summary": summarize(rows, ("profile", "n_exec")), "rows": rows}
    save(res)
    write_csv("latency", rows)
    log_run("latency", f"this_cpu {_f(profiles['this_cpu']['ms'], 3)} ms -> d {profiles['this_cpu']['d']}")
    for name, p in profiles.items():
        print(f"  {name:<13} {_f(p['ms'], 3)} ms → trễ {p['d']} bước · {p['source']}")
    _print_summary("TN G (bonus) · policy học được, tau 0.02, không tiêm lỗi", res["latency"]["summary"],
                   ("profile", "n_exec"))


def cmd_fetch_models(a):
    from robot_lab.sim.models import cache_dir, ensure_models, verify_models
    ensure_models()
    print(f"[OK] Panda model in {cache_dir()} (receipt sha256 {verify_models()[:12]})")


def cmd_all(a):
    for fn in (cmd_tau, cmd_margin, cmd_arm, cmd_handback):
        fn(a)
    if a.bonus:
        for fn in (cmd_ensemble, cmd_jerk, cmd_latency):
            fn(a)


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)

    def add(name, fn, mssv_required=True):
        q = sub.add_parser(name)
        q.add_argument("--mssv", required=mssv_required)
        q.set_defaults(fn=fn, repair=False, operator=False, bonus=False)
        return q

    add("check", cmd_check, mssv_required=False)
    add("fetch-models", cmd_fetch_models, mssv_required=False)
    q = add("predict", cmd_predict)
    q.add_argument("experiment", choices=[*SECTIONS, *(k.lower() for k in SECTIONS)])
    q.add_argument("text", nargs="+")
    add("tau", cmd_tau)
    add("margin", cmd_margin).add_argument("--repair", action="store_true", help="bonus: also run with repair_chunk")
    add("arm", cmd_arm)
    add("handback", cmd_handback).add_argument("--operator", action="store_true",
                                               help="bonus: also run with the SurrogateOperator")
    add("ensemble", cmd_ensemble)
    add("jerk", cmd_jerk)
    add("latency", cmd_latency)
    q = add("all", cmd_all)
    for flag in ("--repair", "--operator", "--bonus"):
        q.add_argument(flag, action="store_true")
    a = p.parse_args(argv)
    a.fn(a)


if __name__ == "__main__":
    if os.name == "nt":
        sys.stdout.reconfigure(encoding="utf-8")
        sys.stderr.reconfigure(encoding="utf-8")
    main()
