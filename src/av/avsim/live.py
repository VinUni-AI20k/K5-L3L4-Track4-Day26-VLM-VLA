"""Live loop between your Python code and the browser viewer (standard library only).

``live(run_fn, params, ...)`` starts a small local web server, shows the av-sim viewer with one
slider, selector or switch per declared parameter, and re-runs ``run_fn`` every time you move a
control or save a watched source file. The log comes back, the viewer swaps it in place (the time
cursor and the camera stay where they are), the previous run stays as a ghost, and the metrics
table shows before and after.

Example:
    >>> from avsim.live import live, Param, Toggle, Gate           # doctest: +SKIP
    >>> def run(kp=0.35, kd=0.8):                                  # a top-level function: runs in a child process
    ...     return my_drive_log(kp, kd)                            # doctest: +SKIP
    >>> lv = live(run, {"kp": Param(0, 2, 0.01, 0.35, hint="stiffness"),
    ...                 "kd": Param(0, 3, 0.01, 0.8)},
    ...           gates=[Gate("collision", "==", False, "no collision")],
    ...           watch=["src/driver.py"])                         # doctest: +SKIP
    >>> lv                                                         # last expression of a notebook cell  # doctest: +SKIP

Security model: the server binds ``127.0.0.1`` only, every request needs a random token, requests
with a foreign ``Host`` or ``Origin`` are refused, no CORS header is ever sent, and the browser can
only send *declared* parameters (type, range and option membership are checked). It never sends
code. See ``docs/live.md``.
"""
from __future__ import annotations

import atexit
import builtins
import dataclasses
import glob as _glob
import hmac
import html as _html
import importlib
import json
import keyword
import mimetypes
import multiprocessing as _mp
import multiprocessing.connection as _mpc
import os
import pickle
import queue
import secrets
import sys
import threading
import time
import traceback
import warnings
import webbrowser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, unquote, urlparse

__all__ = ["live", "Live", "Param", "Choice", "Toggle", "Gate", "Metric", "LiveError", "ParamError", "validate_params",
           "eval_gates", "PROTOCOL"]

PROTOCOL = 1
_MAX_BODY = 64 * 1024
_DATA_EXT = (".bin", ".txt", ".json", ".jpg", ".jpeg", ".png", ".webp")
_HEARTBEAT = 15.0
_OPS = {"<": lambda a, b: a < b, "<=": lambda a, b: a <= b, ">": lambda a, b: a > b, ">=": lambda a, b: a >= b,
        "==": lambda a, b: a == b, "!=": lambda a, b: a != b}


# ----------------------------------------------------------------------------------------------- messages
_MSG = {
    "vi": {
        "invalid_params": "Tham số không hợp lệ: {detail}",
        "timeout": "Chạy quá {s:g} giây nên đã bị dừng. Kiểm tra vòng lặp vô hạn hoặc làm mô phỏng nhẹ hơn.",
        "run_error": "Code của bạn báo lỗi: {exc}{where}",
        "bad_result": "Hàm chạy phải trả về một log (dict có 'frames'). {detail}",
        "import_error": "Không nạp được code: {exc}{where}",
        "worker_crashed": "Tiến trình chạy dừng đột ngột (mã thoát {code}).",
        "superseded": "Đã có yêu cầu mới hơn nên lần chạy này bị bỏ.",
        "busy": "Các lần chạy trước còn treo trong tiến trình notebook. Hãy khởi động lại kernel, hoặc đưa hàm vào một file .py để chạy được ở tiến trình con.",
        "forbidden": "Bị từ chối: {detail}",
        "not_found": "Không có đường dẫn này.",
        "bad_request": "Yêu cầu không hợp lệ: {detail}",
        "where": " (file {file}, dòng {line})",
        "unknown": "tham số lạ {name!r}",
        "type": "{name} phải là {want}",
        "range": "{name}={value:g} ngoài khoảng [{lo:g}, {hi:g}]",
        "option": "{name}={value!r} không nằm trong các lựa chọn {opts}",
        "started": "avsim live đang chạy: {url}",
        "reconf": "avsim live: đã cập nhật hàm chạy và tham số, tab hiện tại tự làm mới: {url}",
        "thread_warn": "run_fn là hàm định nghĩa trong notebook (hoặc lambda) nên chạy ở chế độ luồng (thread): không thể dừng cứng khi quá hạn, "
                       "và biến toàn cục bị giữ giữa các lần chạy. Đưa hàm vào file .py để dùng tiến trình con.",
    },
    "en": {
        "invalid_params": "Invalid parameters: {detail}",
        "timeout": "The run took longer than {s:g} s and was stopped. Look for an endless loop or make the simulation lighter.",
        "run_error": "Your code raised an error: {exc}{where}",
        "bad_result": "The run function must return a log (a dict with 'frames'). {detail}",
        "import_error": "Could not load your code: {exc}{where}",
        "worker_crashed": "The worker process stopped unexpectedly (exit code {code}).",
        "superseded": "A newer request arrived, so this run was dropped.",
        "busy": "Earlier runs are still stuck inside the notebook process. Restart the kernel, or move the function into a .py file so it can run in a child process.",
        "forbidden": "Refused: {detail}",
        "not_found": "No such path.",
        "bad_request": "Bad request: {detail}",
        "where": " (file {file}, line {line})",
        "unknown": "unknown parameter {name!r}",
        "type": "{name} must be {want}",
        "range": "{name}={value:g} is outside [{lo:g}, {hi:g}]",
        "option": "{name}={value!r} is not one of {opts}",
        "started": "avsim live is running: {url}",
        "reconf": "avsim live: run function and parameters updated, the open tab refreshes itself: {url}",
        "thread_warn": "run_fn is defined in a notebook (or is a lambda), so it runs in thread mode: it cannot be killed on timeout and "
                       "module-level state persists between runs. Move the function into a .py file to use a child process.",
    },
}


def _t(lang: str, key: str, **kw) -> str:
    return _MSG.get(lang, _MSG["en"])[key].format(**kw)


class LiveError(RuntimeError):
    """A run failed or was refused. ``.error`` is the structured error object sent to the viewer."""

    def __init__(self, error: dict):
        super().__init__(error.get("message", "live error"))
        self.error = error


class ParamError(ValueError):
    """An incoming parameter value was rejected. ``.name`` names the parameter."""

    def __init__(self, name: str, message: str):
        super().__init__(message)
        self.name = name


# ----------------------------------------------------------------------------------------------- specs
def _is_num(v) -> bool:
    return isinstance(v, (int, float)) and not isinstance(v, bool)


def _same(a, b) -> bool:
    return a == b and isinstance(a, bool) == isinstance(b, bool)


@dataclasses.dataclass(frozen=True)
class Param:
    """A numeric slider.

    Args:
        min: Smallest allowed value.
        max: Largest allowed value.
        step: Slider step (> 0).
        default: Starting value, inside ``[min, max]``.
        unit: Unit text shown next to the value, for example ``"m/s"``.
        hint: One short sentence under the slider.
        label: Display name (default: the parameter name).

    If ``min``, ``max``, ``step`` and ``default`` are all ``int`` the parameter is an integer
    and your function receives an ``int``; otherwise a ``float``.
    """

    min: float
    max: float
    step: float
    default: float
    unit: str = ""
    hint: str = ""
    label: str | None = None

    def __post_init__(self):
        for k in ("min", "max", "step", "default"):
            v = getattr(self, k)
            if not _is_num(v) or v != v or v in (float("inf"), float("-inf")):
                raise ValueError(f"Param.{k} must be a finite number, got {v!r}")
        if not self.min < self.max:
            raise ValueError("Param needs min < max")
        if not self.step > 0:
            raise ValueError("Param.step must be > 0")
        if not self.min <= self.default <= self.max:
            raise ValueError(f"Param.default {self.default} is outside [{self.min}, {self.max}]")

    @property
    def integer(self) -> bool:
        return all(isinstance(v, int) for v in (self.min, self.max, self.step, self.default))

    def to_spec(self, name: str) -> dict:
        return {"name": name, "kind": "number", "label": self.label or name, "min": self.min, "max": self.max, "step": self.step,
                "default": self.default, "unit": self.unit, "hint": self.hint, "integer": self.integer}

    def check(self, name: str, value, lang: str = "vi"):
        if not _is_num(value) or value != value or value in (float("inf"), float("-inf")):
            raise ParamError(name, _t(lang, "type", name=name, want="a finite number" if lang == "en" else "một số hữu hạn"))
        eps = 1e-9 * (self.max - self.min)
        if value < self.min - eps or value > self.max + eps:
            raise ParamError(name, _t(lang, "range", name=name, value=float(value), lo=float(self.min), hi=float(self.max)))
        v = min(self.max, max(self.min, value))  # rounding noise at the edges is clamped; anything further was rejected above
        if self.integer:
            if float(v) != int(round(v)):
                raise ParamError(name, _t(lang, "type", name=name, want="an integer" if lang == "en" else "số nguyên"))
            return int(round(v))
        return float(v)


@dataclasses.dataclass(frozen=True)
class Choice:
    """A selector.

    Args:
        options: Values (``["stanley", "pure_pursuit"]``), ``(value, label)`` pairs, or a ``{value: label}`` dict.
            Values are strings, numbers or booleans.
        default: One of the option values.
        hint: One short sentence under the selector.
        label: Display name (default: the parameter name).
    """

    options: object
    default: object
    hint: str = ""
    label: str | None = None
    unit: str = ""

    def __post_init__(self):
        opts = self.pairs
        if not opts:
            raise ValueError("Choice needs at least one option")
        for v, _ in opts:
            if not isinstance(v, (str, int, float, bool)):
                raise ValueError(f"Choice option values must be str, number or bool, got {v!r}")
        if not any(_same(self.default, v) for v, _ in opts):
            raise ValueError(f"Choice.default {self.default!r} is not one of the options")

    @property
    def pairs(self) -> list:
        o = self.options
        if isinstance(o, dict):
            return [(k, str(v)) for k, v in o.items()]
        out = []
        for item in o:
            if isinstance(item, (tuple, list)) and len(item) == 2:
                out.append((item[0], str(item[1])))
            else:
                out.append((item, str(item)))
        return out

    def to_spec(self, name: str) -> dict:
        return {"name": name, "kind": "choice", "label": self.label or name, "options": [{"value": v, "label": l} for v, l in self.pairs],
                "default": self.default, "unit": self.unit, "hint": self.hint}

    def check(self, name: str, value, lang: str = "vi"):
        for v, _ in self.pairs:
            if _same(value, v):
                return v
        raise ParamError(name, _t(lang, "option", name=name, value=value, opts=[v for v, _ in self.pairs]))


@dataclasses.dataclass(frozen=True)
class Toggle:
    """An on/off switch (your function receives a ``bool``).

    Args:
        default: ``True`` or ``False``.
        hint: One short sentence under the switch.
        label: Display name (default: the parameter name).
    """

    default: bool = False
    hint: str = ""
    label: str | None = None
    unit: str = ""

    def __post_init__(self):
        if not isinstance(self.default, bool):
            raise ValueError("Toggle.default must be True or False")

    def to_spec(self, name: str) -> dict:
        return {"name": name, "kind": "toggle", "label": self.label or name, "default": self.default, "unit": self.unit, "hint": self.hint}

    def check(self, name: str, value, lang: str = "vi"):
        if not isinstance(value, bool):
            raise ParamError(name, _t(lang, "type", name=name, want="true/false"))
        return value


@dataclasses.dataclass(frozen=True)
class Gate:
    """A pass/fail threshold on one metric of the log, shown as a badge.

    Args:
        metric: Key in ``log["metrics"]``.
        op: One of ``<  <=  >  >=  ==  !=``.
        threshold: Number or bool to compare with (``Gate("collision", "==", False)``).
        label: Text on the badge (default: ``metric op threshold``).
    """

    metric: str
    op: str
    threshold: object
    label: str | None = None

    def __post_init__(self):
        if self.op not in _OPS:
            raise ValueError(f"Gate.op must be one of {sorted(_OPS)}, got {self.op!r}")
        if not isinstance(self.threshold, (int, float, bool)) or (isinstance(self.threshold, float) and self.threshold != self.threshold):
            raise ValueError("Gate.threshold must be a number or a bool")

    def to_spec(self) -> dict:
        th = str(self.threshold).lower() if isinstance(self.threshold, bool) else f"{self.threshold:g}"
        return {"metric": self.metric, "op": self.op, "threshold": self.threshold, "label": self.label or f"{self.metric} {self.op} {th}"}


@dataclasses.dataclass(frozen=True)
class Metric:
    """Display information for one metric of the log.

    Args:
        label: Name in the table.
        unit: Unit text.
        higher_is_better: ``True`` / ``False`` colours the change green or red; ``None`` leaves it neutral.
        digits: Decimals shown.
    """

    label: str | None = None
    unit: str = ""
    higher_is_better: bool | None = None
    digits: int | None = None


# (label vi, label en, unit, higher_is_better, digits)
_DEFAULT_METRICS = {
    "rmse_pos": ("RMSE vị trí", "Position RMSE", "m", False, 2), "rmse_vel": ("RMSE vận tốc", "Velocity RMSE", "m/s", False, 2),
    "mota": ("MOTA", "MOTA", "", True, 2), "recall": ("Recall", "Recall", "", True, 2), "precision": ("Precision", "Precision", "", True, 2),
    "id_switches": ("Đổi ID", "ID switches", "", False, 0), "fn": ("Bỏ sót (FN)", "Missed (FN)", "", False, 0),
    "fp": ("Track ma (FP)", "False tracks (FP)", "", False, 0), "occluded_recall": ("Recall khi bị che", "Recall when hidden", "", True, 2),
    "nis_mean": ("NIS trung bình", "Mean NIS", "", None, 2), "nees_mean": ("NEES trung bình", "Mean NEES", "", None, 2),
    "nis_consistent": ("NIS nhất quán", "NIS consistent", "", True, None), "nees_consistent": ("NEES nhất quán", "NEES consistent", "", True, None),
    "ade": ("ADE", "ADE", "m", False, 2), "fde": ("FDE", "FDE", "m", False, 2), "miss_rate": ("Tỉ lệ trượt", "Miss rate", "", False, 2),
    "cte_rms": ("Lệch làn RMS", "Cross-track RMS", "m", False, 2), "cte_max": ("Lệch làn tối đa", "Cross-track max", "m", False, 2),
    "lane_keep_frac": ("Giữ làn", "Lane keeping", "", True, 2), "jerk_max": ("Jerk tối đa", "Jerk max", "m/s³", False, 1),
    "jerk_mean": ("Jerk trung bình", "Jerk mean", "m/s³", False, 2), "lat_acc_max": ("Gia tốc ngang tối đa", "Lateral accel. max", "m/s²", False, 2),
    "min_gap": ("Khoảng cách nhỏ nhất", "Min gap", "m", True, 2), "speed_mean": ("Tốc độ trung bình", "Mean speed", "m/s", None, 1),
    "progress_m": ("Quãng đường", "Progress", "m", True, 0), "time_to_complete": ("Thời gian hoàn thành", "Time to finish", "s", False, 1),
    "completed": ("Hoàn thành", "Completed", "", True, None), "collision": ("Va chạm", "Collision", "", False, None),
    "off_road": ("Ra khỏi đường", "Off road", "", False, None), "length_m": ("Độ dài đường đi", "Path length", "m", False, 1),
    "valid": ("Hợp lệ", "Valid", "", True, None), "collision_free": ("Không va chạm", "Collision free", "", True, None),
    "reaches_goal": ("Tới đích", "Reaches goal", "", True, None),
}


def _norm_params(params) -> dict:
    if not isinstance(params, dict) or not params:
        raise ValueError("params must be a non-empty dict {name: Param | Choice | Toggle}")
    out = {}
    for name, p in params.items():
        if not isinstance(name, str) or not name.isidentifier() or keyword.iskeyword(name) or name.startswith("_"):
            raise ValueError(f"parameter name {name!r} must be a plain Python identifier (it is passed as a keyword argument)")
        if isinstance(p, dict):
            if "options" in p:
                p = Choice(**p)
            elif "min" in p:
                p = Param(**p)
            else:
                p = Toggle(**p)
        if not isinstance(p, (Param, Choice, Toggle)):
            raise ValueError(f"parameter {name!r}: expected Param, Choice or Toggle, got {type(p).__name__}")
        out[name] = p
    return out


def _norm_gates(gates) -> list:
    out = []
    for g in gates or []:
        if isinstance(g, dict):
            g = Gate(**g)
        if not isinstance(g, Gate):
            raise ValueError("gates must be Gate objects or dicts {metric, op, threshold, label}")
        out.append(g)
    return out


def _norm_gate_summary(gs):
    """``None`` or ``{"pass": str, "fail": str}`` (both non-empty strings) -> a plain dict or None."""
    if gs is None:
        return None
    if not isinstance(gs, dict) or set(gs) != {"pass", "fail"} or not all(isinstance(v, str) and v.strip() for v in gs.values()):
        raise ValueError('gate_summary must be None or {"pass": "...", "fail": "..."} with non-empty strings')
    return {"pass": gs["pass"], "fail": gs["fail"]}


def validate_params(specs: dict, incoming, current: dict | None = None, lang: str = "vi") -> dict:
    """Check values coming from the browser against the declared specs.

    Args:
        specs: ``{name: Param | Choice | Toggle}``.
        incoming: ``{name: value}`` from the client. Unknown names are rejected; missing names keep
            their ``current`` value (or the default).
        current: Values to fall back on.
        lang: ``"vi"`` or ``"en"`` for messages.

    Returns:
        A complete ``{name: value}`` with Python types (int, float, bool, or the option value).

    Raises:
        ParamError: unknown name, wrong type, out of range or not an option.
    """
    if not isinstance(incoming, dict):
        raise ParamError("params", _t(lang, "type", name="params", want="an object" if lang == "en" else "một đối tượng JSON"))
    for k in incoming:
        if k not in specs:
            raise ParamError(str(k), _t(lang, "unknown", name=k))
    out = {}
    for name, sp in specs.items():
        if name in incoming:
            out[name] = sp.check(name, incoming[name], lang)
        elif current is not None and name in current:
            out[name] = current[name]
        else:
            out[name] = sp.default
    return out


def eval_gates(gates, metrics: dict | None) -> dict:
    """Evaluate gates on a metrics dict (the same rules as the viewer).

    Returns:
        ``{"items": [{"metric", "op", "threshold", "label", "value", "state"}], "passed": n, "failed": n, "unknown": n, "total": n}``
        where ``state`` is ``"pass"``, ``"fail"`` or ``"unknown"`` (metric missing or not comparable).
    """
    items, n = [], {"pass": 0, "fail": 0, "unknown": 0}
    for g in _norm_gates(gates):
        v = (metrics or {}).get(g.metric)
        if v is None or isinstance(v, str) or (isinstance(v, float) and v != v):
            st = "unknown"
        else:
            st = "pass" if _OPS[g.op](float(v), float(g.threshold)) else "fail"
        n[st] += 1
        d = g.to_spec()
        d.update(value=v, state=st)
        items.append(d)
    return {"items": items, "passed": n["pass"], "failed": n["fail"], "unknown": n["unknown"], "total": len(items)}


# ----------------------------------------------------------------------------------------------- child process
def _short_path(p: str) -> str:
    home = os.path.expanduser("~")
    return ("~" + p[len(home):]) if home and home != "~" and p.startswith(home) else p


def _error_from_exc(kind: str, exc: BaseException, lang: str, **extra) -> dict:
    """Friendly structured error from an exception raised by student code (last traceback lines kept)."""
    here = os.path.abspath(__file__)
    frames = traceback.extract_tb(exc.__traceback__)
    mine = [f for f in frames if os.path.abspath(f.filename) != here and "multiprocessing" not in f.filename and "importlib" not in f.filename]
    last = mine[-1] if mine else (frames[-1] if frames else None)
    name = type(exc).__name__
    text = f"{name}: {exc}".strip().rstrip(":")
    where = _t(lang, "where", file=os.path.basename(last.filename), line=last.lineno) if last else ""
    lines = []
    for f in mine[-4:] or frames[-4:]:
        lines.append(f'  {_short_path(f.filename)}:{f.lineno} in {f.name}')
        if f.line:
            lines.append(f"    {f.line}")
    lines.append(text)
    detail = "\n".join(lines)
    if len(detail) > 1200:
        detail = "…" + detail[-1200:]
    err = {"kind": kind, "message": _t(lang, kind, exc=text[:300], where=where), "exception": name, "detail": detail}
    if last:
        err.update(file=os.path.basename(last.filename), line=last.lineno)
    err.update(extra)
    return err


def _load_target(target):
    kind, val = target
    if kind == "pickle":
        return pickle.loads(val)
    mod, _, attr = val.partition(":")
    obj = importlib.import_module(mod)
    for part in attr.split("."):
        obj = getattr(obj, part)
    return obj


def _extract_log(res):
    if isinstance(res, dict) and "frames" not in res and isinstance(res.get("log"), dict):
        res = res["log"]  # run_episode(...) result
    return res


def _check_log(res, lang: str):
    """Return ``None`` if ``res`` looks like a log, else a short problem text."""
    if not isinstance(res, dict):
        return (f"Nhận được: {type(res).__name__}." if lang == "vi" else f"Got: {type(res).__name__}.")
    fr = res.get("frames")
    if not isinstance(fr, list) or len(fr) < 2:
        return "Thiếu 'frames' (cần ít nhất 2 khung)." if lang == "vi" else "Missing 'frames' (need at least 2)."
    try:
        from .log import validate_log
        bad = validate_log(res, strict=False)
    except Exception:  # pragma: no cover - validator trouble must not hide a good log
        bad = []
    return ("; ".join(bad[:2]) or None) if bad else None


def _dumps(obj) -> str:
    def default(o):
        from .show import _plain
        return _plain(o)
    try:
        return json.dumps(obj, separators=(",", ":"), allow_nan=False, default=default)
    except (ValueError, TypeError):
        from .show import _plain
        return json.dumps(_plain(obj), separators=(",", ":"), allow_nan=False)


def _run_and_pack(fn, params: dict, lang: str):
    """Run the function, validate and serialise. Returns ``('ok', raw_json)`` or ``('err', error_dict)``."""
    t0 = time.perf_counter()
    try:
        res = _extract_log(fn(**params))
    except BaseException as e:  # noqa: BLE001 - student code may raise anything, even SystemExit
        return "err", _error_from_exc("run_error", e, lang)
    problem = _check_log(res, lang)
    if problem is not None:
        return "err", {"kind": "bad_result", "message": _t(lang, "bad_result", detail=problem), "detail": problem}
    try:
        raw = _dumps(res)
    except BaseException as e:  # noqa: BLE001
        return "err", _error_from_exc("bad_result", e, lang)
    metrics = res.get("metrics") if isinstance(res.get("metrics"), dict) else None
    return "ok", raw, round((time.perf_counter() - t0) * 1000.0, 1), (json.loads(_dumps(metrics)) if metrics is not None else None)


def _child_main(conn, target, lang):
    """Entry point of a worker process: import, say ready, run one job, exit."""
    def watchdog():
        pp = _mp.parent_process()
        while pp is not None and pp.is_alive():
            time.sleep(1.0)
        os._exit(0)
    threading.Thread(target=watchdog, daemon=True).start()
    try:
        fn = _load_target(target)
    except BaseException as e:  # noqa: BLE001
        try:
            conn.send(("err", _error_from_exc("import_error", e, lang)))
        except Exception:
            pass
        return
    try:
        conn.send(("ready",))
        params = conn.recv()
    except (EOFError, OSError):
        return
    out = _run_and_pack(fn, params, lang)
    try:
        conn.send(out)
    except (OSError, ValueError):
        pass


# ----------------------------------------------------------------------------------------------- backends
class _Handle:
    """One run in flight; ``cancel()`` is called when a newer request arrives or the server stops."""

    def __init__(self, gen: int):
        self.gen = gen
        self.cancelled = False

    def cancel(self):
        self.cancelled = True


def _superseded(lang):
    return {"kind": "superseded", "message": _t(lang, "superseded")}


class _ProcessBackend:
    """Runs each job in a fresh spawned process. One idle worker is kept warm (imports done) so a
    run starts in milliseconds; it is replaced after every job and thrown away on source change."""

    mode = "process"

    def __init__(self, target, lang):
        self.target, self.lang = target, lang
        self.ctx = _mp.get_context("spawn")
        self._lock = threading.Lock()
        self._standby = None
        self._closed = False
        self._spawn_standby()

    def _spawn_standby(self):
        with self._lock:
            if self._closed or self._standby is not None:
                return
            parent, child = self.ctx.Pipe(duplex=True)
            proc = self.ctx.Process(target=_child_main, args=(child, self.target, self.lang), daemon=True)
            proc.start()
            child.close()
            self._standby = (proc, parent)

    @staticmethod
    def _kill(w):
        proc, conn = w
        try:
            conn.close()
        except OSError:
            pass
        if proc.is_alive():
            proc.terminate()
            proc.join(0.5)
            if proc.is_alive():
                proc.kill()
                proc.join(1.0)
        else:
            proc.join(0.1)

    def invalidate(self, changed=None):
        """Source changed: the warm worker has stale imports, drop it. (Jobs always start fresh anyway.)"""
        with self._lock:
            w, self._standby = self._standby, None
        if w:
            self._kill(w)
        self._spawn_standby()

    def run(self, params, handle: _Handle, timeout: float):
        with self._lock:
            w, self._standby = self._standby, None
        if w is None:
            self._spawn_standby()
            with self._lock:
                w, self._standby = self._standby, None
        if w is None:
            return "err", {"kind": "worker_crashed", "message": _t(self.lang, "worker_crashed", code="?")}
        proc, conn = w
        t0 = time.monotonic()
        sent = False
        try:
            self._spawn_standby()  # next job's worker imports while this one computes
            while True:
                if handle.cancelled:
                    return "err", _superseded(self.lang)
                if time.monotonic() - t0 > timeout:
                    return "err", {"kind": "timeout", "message": _t(self.lang, "timeout", s=timeout), "timeout_s": timeout}
                ready = _mpc.wait([conn, proc.sentinel], timeout=0.03)
                if conn in ready:
                    try:
                        msg = conn.recv()
                    except (EOFError, OSError):
                        msg = None
                    if msg is None:
                        code = proc.exitcode
                        return "err", {"kind": "worker_crashed", "message": _t(self.lang, "worker_crashed", code=code), "exit_code": code}
                    if msg[0] == "ready" and not sent:
                        conn.send(params)
                        sent = True
                        continue
                    return msg
                if proc.sentinel in ready and conn not in ready:
                    if conn.poll(0.05):
                        continue
                    proc.join(0.2)
                    return "err", {"kind": "worker_crashed", "message": _t(self.lang, "worker_crashed", code=proc.exitcode), "exit_code": proc.exitcode}
        finally:
            self._kill(w)

    def close(self):
        with self._lock:
            self._closed = True
            w, self._standby = self._standby, None
        if w:
            self._kill(w)


class _ThreadBackend:
    """Runs jobs in a daemon thread of this process. Needed for lambdas and notebook-defined functions
    (a child process cannot import them). Cannot be killed: a timed-out or cancelled run is abandoned."""

    mode = "thread"
    MAX_STUCK = 3

    def __init__(self, fn, lang, watch_modules=None):
        self.fn, self.lang = fn, lang
        self._stuck = []

    def invalidate(self, changed=None):
        importlib.invalidate_caches()
        paths = {os.path.abspath(p) for p in (changed or [])}
        for m in list(sys.modules.values()):
            f = getattr(m, "__file__", None)
            if f and os.path.abspath(f) in paths:
                importlib.reload(m)  # may raise: the caller turns it into an import_error result

    def run(self, params, handle: _Handle, timeout: float):
        self._stuck = [t for t in self._stuck if t.is_alive()]
        if len(self._stuck) >= self.MAX_STUCK:
            return "err", {"kind": "busy", "message": _t(self.lang, "busy")}
        box, done = {}, threading.Event()

        def work():
            box["r"] = _run_and_pack(self.fn, params, self.lang)
            done.set()
        th = threading.Thread(target=work, name="avsim-live-run", daemon=True)
        th.start()
        t0 = time.monotonic()
        while not done.wait(0.03):
            if handle.cancelled:
                self._stuck.append(th)
                return "err", _superseded(self.lang)
            if time.monotonic() - t0 > timeout:
                self._stuck.append(th)
                return "err", {"kind": "timeout", "message": _t(self.lang, "timeout", s=timeout), "timeout_s": timeout}
        return box["r"]

    def close(self):
        pass


def _resolve_backend(run_fn, mode: str, lang: str):
    """Choose a process or thread backend for ``run_fn``; returns ``(backend, warning_or_None)``."""
    if mode not in ("auto", "process", "thread"):
        raise ValueError("mode must be 'auto', 'process' or 'thread'")
    if isinstance(run_fn, str):
        if ":" not in run_fn or not all(run_fn.partition(":")):
            raise ValueError("run_fn as a string must look like 'package.module:function'")
        if mode == "thread":
            return _ThreadBackend(_load_target(("ref", run_fn)), lang), None
        return _ProcessBackend(("ref", run_fn), lang), None
    if not callable(run_fn):
        raise TypeError("run_fn must be a function or a 'module:function' string")
    if mode == "thread":
        return _ThreadBackend(run_fn, lang), None
    reason = None
    qual = getattr(run_fn, "__qualname__", "")
    modname = getattr(run_fn, "__module__", None)
    in_notebook = "ipykernel" in sys.modules or hasattr(builtins, "get_ipython")
    main = sys.modules.get("__main__")
    if "<lambda>" in qual or "<locals>" in qual:
        reason = "lambda or nested function"
    elif modname == "__main__" and (in_notebook or not getattr(main, "__file__", None)):
        reason = "defined in a notebook or interactive session"
    else:
        try:
            if modname and modname != "__main__" and qual and "." not in qual and getattr(importlib.import_module(modname), qual, None) is run_fn:
                return _ProcessBackend(("ref", f"{modname}:{qual}"), lang), None
            return _ProcessBackend(("pickle", pickle.dumps(run_fn)), lang), None
        except Exception as e:  # noqa: BLE001 - unpicklable: fall back
            reason = f"cannot be pickled ({type(e).__name__})"
    if mode == "process":
        raise LiveError({"kind": "bad_request", "message": f"run_fn cannot run in a child process: {reason}. Put it in a .py file or pass 'module:function'."})
    return _ThreadBackend(run_fn, lang), _t(lang, "thread_warn")


# ----------------------------------------------------------------------------------------------- watcher
def _expand(paths) -> list:
    out = []
    for p in paths:
        p = os.fspath(p)
        if any(c in p for c in "*?["):
            out.extend(_glob.glob(p, recursive=True))
        elif os.path.isdir(p):
            out.extend(str(q) for q in Path(p).rglob("*.py") if "__pycache__" not in q.parts)
        else:
            out.append(p)
    return sorted({os.path.abspath(p) for p in out})


def _stat(p):
    try:
        s = os.stat(p)
        return (s.st_mtime_ns, s.st_size)
    except OSError:
        return None


class _Watcher(threading.Thread):
    def __init__(self, paths, on_change, interval=0.5, settle=0.15):
        super().__init__(name="avsim-live-watch", daemon=True)
        self.paths, self.on_change, self.interval, self.settle = list(paths), on_change, interval, settle
        self.stop_evt = threading.Event()
        self.snap = {p: _stat(p) for p in _expand(self.paths)}

    def run(self):
        while not self.stop_evt.wait(self.interval):
            cur = {p: _stat(p) for p in _expand(self.paths)}
            changed = sorted(p for p in set(cur) | set(self.snap) if cur.get(p) != self.snap.get(p))
            if not changed:
                continue
            # editors write in two steps; wait until the files stop changing
            while not self.stop_evt.wait(self.settle):
                again = {p: _stat(p) for p in changed}
                if all(again[p] == cur.get(p) for p in changed):
                    break
                cur.update(again)
            self.snap = cur
            try:
                self.on_change(changed)
            except Exception:  # noqa: BLE001 - never kill the watcher
                traceback.print_exc()


# ----------------------------------------------------------------------------------------------- page
def _page(title: str, lang: str, data: bool = False) -> str:
    from .show import _bundle
    ds = ",dataset:{url:location.origin+'/data/',token:q.get('token')||''}" if data else ""
    boot = ("(function(){var q=new URLSearchParams(location.search);"
            "var v=AVSim.mount('#app',{theme:q.get('theme')||'dark',live:{url:location.origin,token:q.get('token')||'',lang:q.get('lang')||%s}%s});"
            "window.sim=v;window.addEventListener('pagehide',function(){try{v.destroy()}catch(e){}});})();" % (json.dumps(lang), ds))
    return ("<!doctype html>\n<html lang=\"%s\"><head><meta charset=\"utf-8\"><meta name=\"viewport\" content=\"width=device-width, initial-scale=1\">"
            "<meta name=\"referrer\" content=\"no-referrer\"><link rel=\"icon\" href=\"data:,\"><title>%s</title>"
            "<style>html,body{margin:0;height:100%%;background:#04060c;overflow:hidden}#app{position:fixed;inset:0}</style></head>"
            "<body><div id=\"app\"></div><script>%s</script><script>%s</script></body></html>") % (_html.escape(lang), _html.escape(title), _bundle(), boot)


_CSP = ("default-src 'none'; script-src 'unsafe-inline'; style-src 'unsafe-inline'; img-src 'self' data: blob:; "
        "connect-src 'self'; font-src 'self' data:; worker-src blob:; base-uri 'none'; form-action 'none'")


# ----------------------------------------------------------------------------------------------- server
class _Sub:
    def __init__(self, client):
        self.client = client
        self.q = queue.Queue()


class _LiveServer:
    """State shared by the HTTP handlers, the runner and the watcher. One per process."""

    def __init__(self, port=0):
        self.token = secrets.token_urlsafe(24)
        self.lock = threading.RLock()
        self.exec_lock = threading.Lock()
        self.subs: list[_Sub] = []
        self.history: list[dict] = []
        self.gen = 0
        self.seq = 0
        self.active: _Handle | None = None
        self.backend = None
        self.watcher = None
        self.revision = 0
        self.values: dict = {}
        self.cached = None  # (params, envelope) of the last good run
        self.last_raw = None
        self._last_log = None
        self.stopped = False
        self.data_root = None
        self.data_files: set = set()
        self.data_list: list = []
        self.httpd = ThreadingHTTPServer(("127.0.0.1", port), _make_handler(self))
        self.httpd.daemon_threads = True
        self.httpd.block_on_close = False
        self.port = self.httpd.server_address[1]
        self.thread = threading.Thread(target=self.httpd.serve_forever, kwargs={"poll_interval": 0.1}, name="avsim-live-http", daemon=True)
        self.thread.start()
        self._page_cache = None

    # -- configuration ---------------------------------------------------------------------------
    def configure(self, run_fn, params, gates, metrics, watch, title, height, compare, lang, timeout, debounce, mode, gate_summary=None,
                  data=None):
        specs = _norm_params(params)
        data_root, data_list = None, []
        if data is not None:
            data_root = os.path.realpath(os.fspath(data))
            if not os.path.isdir(data_root):
                raise ValueError(f"data folder not found: {data}")
            from .realdata.discover import list_files
            data_list = [f for f in list_files(data_root) if f.lower().endswith(_DATA_EXT)]
        gl = _norm_gates(gates)
        gsum = _norm_gate_summary(gate_summary)
        if not _is_num(timeout) or timeout <= 0:
            raise ValueError("timeout must be a positive number of seconds")
        if lang not in _MSG:
            raise ValueError("lang must be 'vi' or 'en'")
        backend, warn = _resolve_backend(run_fn, mode, lang)
        with self.lock:
            old_backend, old_watch = self.backend, self.watcher
            first = old_backend is None
            self.gen += 1
            if self.active:
                self.active.cancel()
            self.specs, self.gates, self.lang, self.gate_summary = specs, gl, lang, gsum
            self.user_metrics = _norm_metric_map(metrics)
            self.title = title or "av-sim live"
            self.height, self.compare, self.timeout, self.debounce = int(height), bool(compare), float(timeout), float(debounce)
            self.backend = backend
            self.data_root, self.data_list, self.data_files = data_root, data_list, set(data_list)
            self.run_fn_repr = run_fn if isinstance(run_fn, str) else getattr(run_fn, "__qualname__", repr(run_fn))
            prev = self.values
            self.values = {}
            for n, sp in specs.items():
                try:
                    self.values[n] = sp.check(n, prev[n], lang) if n in prev else sp.default
                except ParamError:
                    self.values[n] = sp.default
            self.cached = None
            self.revision += 1
            self.watch = list(watch or [])
            self.watcher = None
            if self.watch:
                self.watcher = _Watcher(self.watch, self.on_source_changed)
                self.watcher.start()
            self._page_cache = None
        if old_watch:
            old_watch.stop_evt.set()
        if old_backend:
            old_backend.close()
        if warn:
            warnings.warn(warn, RuntimeWarning, stacklevel=4)
        if not first:
            self.broadcast("reconfigured", {"spec": self.spec()})
        return warn

    def metric_info(self) -> dict:
        lang = self.lang
        info = {}
        for k, (lv, le, unit, hib, digits) in _DEFAULT_METRICS.items():
            info[k] = {"label": lv if lang == "vi" else le, "unit": unit, "higher_is_better": hib, "digits": digits}
        for g in self.gates:
            if g.metric not in info:
                info[g.metric] = {"label": g.metric, "unit": "", "higher_is_better": None, "digits": None}
            if info[g.metric]["higher_is_better"] is None and g.op in ("<", "<=", ">", ">="):
                info[g.metric]["higher_is_better"] = g.op in (">", ">=")
        for k, m in self.user_metrics.items():
            cur = info.setdefault(k, {"label": k, "unit": "", "higher_is_better": None, "digits": None})
            if m.label is not None:
                cur["label"] = m.label
            if m.unit:
                cur["unit"] = m.unit
            if m.higher_is_better is not None:
                cur["higher_is_better"] = m.higher_is_better
            if m.digits is not None:
                cur["digits"] = m.digits
        return info

    def spec(self) -> dict:
        with self.lock:
            return {"protocol": PROTOCOL, "revision": self.revision, "title": self.title, "lang": self.lang, "compare": self.compare,
                    "mode": self.backend.mode, "timeout_s": self.timeout, "debounce_ms": 150,
                    "params": [sp.to_spec(n) for n, sp in self.specs.items()], "gates": [g.to_spec() for g in self.gates], "gate_summary": self.gate_summary,
                    "metrics": self.metric_info(), "values": dict(self.values), "data": self.data_root is not None,
                    "watch": [os.path.basename(p) for p in _expand(self.watch)] if self.watch else []}

    # -- events ----------------------------------------------------------------------------------
    def subscribe(self, client) -> _Sub:
        s = _Sub(client)
        with self.lock:
            self.subs.append(s)
        return s

    def unsubscribe(self, s):
        with self.lock:
            if s in self.subs:
                self.subs.remove(s)

    def broadcast(self, event: str, data, exclude_client=None):
        raw = data if isinstance(data, str) else json.dumps(data, separators=(",", ":"), allow_nan=False)
        with self.lock:
            subs = list(self.subs)
        for s in subs:
            if exclude_client is not None and s.client == exclude_client:
                continue
            s.q.put((event, raw))

    # -- running ---------------------------------------------------------------------------------
    def execute(self, params: dict, origin: str = "client", client=None, use_cache: bool = True) -> dict:
        """Validate, debounce, cancel older runs, run, record. Returns the response envelope (``raw_log`` holds the log JSON)."""
        lang = self.lang
        try:
            values = validate_params(self.specs, params, self.values, lang)
        except ParamError as e:
            return {"ok": False, "status": 400, "origin": origin, "error": {"kind": "invalid_params", "message": _t(lang, "invalid_params", detail=str(e)),
                                                                           "param": e.name}}
        with self.lock:
            self.gen += 1
            gen = self.gen
            if self.active:
                self.active.cancel()
            cached = self.cached
        if use_cache and cached is not None and cached[0] == values:
            with self.lock:
                self.values = dict(values)
            return dict(cached[1], cached=True, origin=origin)
        if self.debounce:
            time.sleep(self.debounce)
        if self.gen != gen:
            return {"ok": False, "status": 409, "origin": origin, "error": _superseded(lang)}
        with self.exec_lock:
            with self.lock:
                if self.gen != gen or self.stopped:
                    return {"ok": False, "status": 409, "origin": origin, "error": _superseded(lang)}
                handle = _Handle(gen)
                self.active = handle
                self.values = dict(values)
                backend = self.backend
            self.broadcast("status", {"state": "running", "origin": origin}, exclude_client=client)
            t0 = time.perf_counter()
            try:
                out = backend.run(values, handle, self.timeout)
            except BaseException as e:  # noqa: BLE001 - e.g. a failed reload in thread mode
                out = ("err", _error_from_exc("import_error", e, lang))
            with self.lock:
                if self.active is handle:
                    self.active = None
        wall = round((time.perf_counter() - t0) * 1000.0, 1)
        if out[0] == "err" and out[1].get("kind") == "superseded":
            return {"ok": False, "status": 409, "origin": origin, "error": out[1]}
        with self.lock:
            self.seq += 1
            seq = self.seq
        base = {"seq": seq, "origin": origin, "params": values, "revision": self.revision, "elapsed_ms": out[2] if out[0] == "ok" else wall, "wall_ms": wall}
        if out[0] == "ok":
            raw = out[1]
            metrics = out[3]
            env = dict(base, ok=True, status=200, metrics=metrics, raw_log=raw, cached=False)
            with self.lock:
                self.cached = (values, env)
                self.last_raw, self._last_log = raw, None
                self._record(env, None)
        else:
            err = out[1]
            status = {"timeout": 408, "run_error": 200, "import_error": 200, "bad_result": 200, "busy": 503, "worker_crashed": 200}.get(err["kind"], 200)
            env = dict(base, ok=False, status=status, error=err)
            with self.lock:
                self._record(env, err)
        self.broadcast("log" if env["ok"] else "run_error", envelope_json(env), exclude_client=client)
        return env

    def _record(self, env, err):
        g = eval_gates(self.gates, env.get("metrics")) if env["ok"] else None
        self.history.append({"seq": env["seq"], "t": time.time(), "origin": env["origin"], "ok": env["ok"], "params": dict(env["params"]),
                             "metrics": env.get("metrics"), "elapsed_ms": env["elapsed_ms"],
                             "gates_passed": g["passed"] if g else None, "gates_total": g["total"] if g else None,
                             "error": err["kind"] if err else None})
        del self.history[:-200]

    def on_source_changed(self, changed):
        names = [os.path.basename(p) for p in changed]
        with self.lock:
            backend = self.backend
            self.cached = None
        self.broadcast("reload", {"files": names, "at": time.time()})
        err = None
        try:
            backend.invalidate(changed)
        except BaseException as e:  # noqa: BLE001
            err = _error_from_exc("import_error", e, self.lang)
        if err is not None:
            with self.lock:
                self.seq += 1
                env = {"ok": False, "status": 200, "seq": self.seq, "origin": "reload", "params": dict(self.values), "error": err, "elapsed_ms": 0, "wall_ms": 0}
                self._record(env, err)
            self.broadcast("run_error", envelope_json(env))
            return
        threading.Thread(target=self.execute, args=(dict(self.values), "reload", None, False), name="avsim-live-rerun", daemon=True).start()

    @property
    def last_log(self):
        with self.lock:
            if self._last_log is None and self.last_raw is not None:
                self._last_log = json.loads(self.last_raw)
            return self._last_log

    # -- lifecycle -------------------------------------------------------------------------------
    def page(self) -> bytes:
        with self.lock:
            if self._page_cache is None:
                self._page_cache = _page(self.title, self.lang, self.data_root is not None).encode("utf-8")
            return self._page_cache

    def stop(self):
        with self.lock:
            if self.stopped:
                return
            self.stopped = True
            self.gen += 1
            if self.active:
                self.active.cancel()
            w, b = self.watcher, self.backend
            subs = list(self.subs)
        for s in subs:
            s.q.put(None)
        if w:
            w.stop_evt.set()
        try:
            self.httpd.shutdown()
        finally:
            self.httpd.server_close()
        if b:
            b.close()
        self.thread.join(2.0)


def _norm_metric_map(metrics) -> dict:
    out = {}
    for k, m in (metrics or {}).items():
        if isinstance(m, dict):
            m = Metric(**m)
        if not isinstance(m, Metric):
            raise ValueError("metrics must map names to Metric objects or dicts")
        out[str(k)] = m
    return out


def envelope_json(env: dict) -> str:
    """Serialise a response envelope, splicing the already-serialised log in without re-encoding it."""
    d = {k: v for k, v in env.items() if k not in ("raw_log", "status")}
    head = json.dumps(d, separators=(",", ":"), allow_nan=False, default=str, ensure_ascii=False)
    if env.get("raw_log") is not None:
        return head[:-1] + ',"log":' + env["raw_log"] + "}"
    return head


# ----------------------------------------------------------------------------------------------- HTTP
def _make_handler(srv: _LiveServer):
    class Handler(BaseHTTPRequestHandler):
        server_version = "avsim-live"
        sys_version = ""

        def log_message(self, *a):  # silent
            pass

        # -- helpers
        def _send(self, status, body: bytes, ctype="application/json; charset=utf-8", extra=None):
            self.send_response(status)
            self.send_header("Content-Type", ctype)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.send_header("X-Content-Type-Options", "nosniff")
            self.send_header("Referrer-Policy", "no-referrer")
            self.send_header("Cross-Origin-Resource-Policy", "same-origin")
            for k, v in (extra or {}).items():
                self.send_header(k, v)
            self.end_headers()
            try:
                self.wfile.write(body)
            except (BrokenPipeError, ConnectionResetError):
                pass

        def _json(self, status, obj):
            self._send(status, json.dumps(obj, separators=(",", ":"), allow_nan=False, default=str, ensure_ascii=False).encode("utf-8"))

        def _err(self, status, kind, **kw):
            lang = getattr(srv, "lang", "vi")
            self._json(status, {"ok": False, "error": {"kind": kind, "message": _t(lang, kind, **kw)}})

        def _guard(self) -> bool:
            """Host, Origin, fetch-metadata and token checks. Returns True when the request may proceed."""
            host = (self.headers.get("Host") or "").lower()
            allowed_hosts = {f"127.0.0.1:{srv.port}", f"localhost:{srv.port}"}
            if host not in allowed_hosts:
                self._err(403, "forbidden", detail="host")
                return False
            origin = self.headers.get("Origin")
            if origin is not None and origin not in {f"http://{h}" for h in allowed_hosts}:
                self._err(403, "forbidden", detail="origin")
                return False
            site = self.headers.get("Sec-Fetch-Site")
            if site is not None and site not in ("same-origin", "none"):
                self._err(403, "forbidden", detail="cross-site")
                return False
            tok = self.headers.get("X-AVSim-Token") or parse_qs(urlparse(self.path).query).get("token", [""])[0]
            if not hmac.compare_digest(tok.encode("utf-8"), srv.token.encode("utf-8")):
                self._err(403, "forbidden", detail="token")
                return False
            return True

        # -- routes
        def do_GET(self):  # noqa: N802
            if srv.stopped:
                return self._err(503, "bad_request", detail="stopped")
            path = urlparse(self.path).path
            is_data = path.startswith("/data/") and srv.data_root is not None
            if path not in ("/", "/index.html", "/spec", "/events") and not is_data:
                return self._err(404, "not_found")
            if not self._guard():
                return
            if is_data:
                return self._data(path)
            if path in ("/", "/index.html"):
                return self._send(200, srv.page(), "text/html; charset=utf-8", {"Content-Security-Policy": _CSP})
            if path == "/spec":
                return self._json(200, srv.spec())
            self._events()

        def do_POST(self):  # noqa: N802
            if srv.stopped:
                return self._err(503, "bad_request", detail="stopped")
            path = urlparse(self.path).path
            if path != "/run":
                return self._err(404, "not_found")
            if not self._guard():
                return
            ctype = (self.headers.get("Content-Type") or "").split(";")[0].strip().lower()
            if ctype != "application/json":
                return self._err(415, "bad_request", detail="Content-Type must be application/json")
            try:
                n = int(self.headers.get("Content-Length") or "0")
            except ValueError:
                n = -1
            if n < 0 or n > _MAX_BODY:
                return self._err(413, "bad_request", detail="body too large")
            try:
                body = json.loads(self.rfile.read(n) or b"{}")
                if not isinstance(body, dict) or not isinstance(body.get("params", {}), dict):
                    raise ValueError("expected {params: {...}}")
            except ValueError as e:
                return self._err(400, "bad_request", detail=str(e)[:120])
            client = body.get("client") if isinstance(body.get("client"), str) else None
            env = srv.execute(body.get("params", {}), "client", client)
            self._send(env["status"], envelope_json(env).encode("utf-8"))

        def _data(self, path):
            """Read-only access to the files of the ``data`` folder listed in the manifest (no traversal)."""
            if path == "/data/manifest.json":
                return self._json(200, {"version": 1, "files": srv.data_list})
            rel = unquote(path[len("/data/"):])
            root = srv.data_root
            if rel not in srv.data_files or root is None:
                return self._err(404, "not_found")
            full = os.path.realpath(os.path.join(root, *rel.split("/")))
            if not full.startswith(root + os.sep) or not os.path.isfile(full):
                return self._err(404, "not_found")
            with open(full, "rb") as f:
                body = f.read()
            ctype = mimetypes.guess_type(full)[0] or "application/octet-stream"
            self._send(200, body, ctype)

        def _events(self):
            q = parse_qs(urlparse(self.path).query)
            client = (q.get("client", [""])[0] or None)
            sub = srv.subscribe(client)
            try:
                self.send_response(200)
                self.send_header("Content-Type", "text/event-stream; charset=utf-8")
                self.send_header("Cache-Control", "no-store")
                self.send_header("X-Accel-Buffering", "no")
                self.send_header("Connection", "close")
                self.end_headers()
                hello = json.dumps({"protocol": PROTOCOL, "revision": srv.revision, "mode": srv.backend.mode})
                self.wfile.write(f"retry: 1500\nevent: hello\ndata: {hello}\n\n".encode("utf-8"))
                self.wfile.flush()
                while not srv.stopped:
                    try:
                        item = sub.q.get(timeout=_HEARTBEAT)
                    except queue.Empty:
                        self.wfile.write(b": ping\n\n")
                        self.wfile.flush()
                        continue
                    if item is None:
                        break
                    ev, raw = item
                    self.wfile.write(f"event: {ev}\ndata: {raw}\n\n".encode("utf-8"))
                    self.wfile.flush()
            except (BrokenPipeError, ConnectionResetError, OSError):
                pass
            finally:
                srv.unsubscribe(sub)

    return Handler


# ----------------------------------------------------------------------------------------------- public API
_SERVER: _LiveServer | None = None
_GLOBAL = threading.Lock()


class Live:
    """Handle returned by :func:`live`. Displays itself in a notebook (an iframe to the local server).

    Attributes:
        url: The address to open in a browser tab (contains the access token).
        port: The local port.
    """

    def __init__(self, server: _LiveServer, height: int):
        self._srv = server
        self.height = height

    # -- identity
    @property
    def port(self) -> int:
        return self._srv.port

    @property
    def url(self) -> str:
        return f"http://127.0.0.1:{self._srv.port}/?token={self._srv.token}"

    @property
    def mode(self) -> str:
        """``"process"`` (child process per run) or ``"thread"`` (notebook fallback)."""
        return self._srv.backend.mode

    @property
    def spec(self) -> dict:
        """The parameter/gate/metric spec the viewer receives from ``GET /spec``."""
        return self._srv.spec()

    @property
    def params(self) -> dict:
        """Current parameter values."""
        with self._srv.lock:
            return dict(self._srv.values)

    @property
    def last_log(self):
        """The log of the last successful run (``None`` before the first one)."""
        return self._srv.last_log

    @property
    def history(self) -> list:
        """Every run so far: ``{seq, t, origin, ok, params, metrics, elapsed_ms, gates_passed, gates_total, error}``."""
        with self._srv.lock:
            return [dict(h) for h in self._srv.history]

    # -- actions
    def rerun(self, **params):
        """Run again now (blocking) with the current parameters, optionally overriding some, and push the result to open tabs.

        Returns:
            The new log (dict).

        Raises:
            LiveError: if the run failed or timed out (``.error`` has the structured error).
        """
        merged = {**self.params, **params}
        env = self._srv.execute(merged, "rerun", use_cache=False)
        if not env["ok"]:
            raise LiveError(env["error"])
        return self.last_log

    def save_config(self, path) -> str:
        """Write the current parameters as flat JSON (``{"kp": 0.35, ...}``), ready for ``run(**json.load(f))`` or a config file.

        Args:
            path: Output file.

        Returns:
            The path.
        """
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        Path(path).write_text(json.dumps(self.params, indent=2, sort_keys=True) + "\n", encoding="utf-8")
        return os.fspath(path)

    def open(self) -> bool:
        """Open the viewer in the default browser."""
        return webbrowser.open(self.url)

    def wait(self, open_browser: bool = True):
        """Block until Ctrl+C (for scripts and editors, where the process would otherwise exit and take the server with it)."""
        print(_t(self._srv.lang, "started", url=self.url), flush=True)
        if open_browser:
            self.open()
        try:
            while not self._srv.stopped:
                time.sleep(0.25)
        except KeyboardInterrupt:
            pass
        finally:
            self.stop()

    def stop(self):
        """Stop the server, the watcher and every worker process. Safe to call twice."""
        global _SERVER
        with _GLOBAL:
            if _SERVER is self._srv:
                _SERVER = None
        self._srv.stop()

    # -- display
    def _repr_html_(self) -> str:
        u = _html.escape(self.url + "&embed=1", quote=True)
        return (f'<div class="avsim-nb" style="margin:4px 0"><iframe title="av-sim live" src="{u}" loading="lazy" allow="fullscreen; clipboard-write" '
                f'style="width:100%;height:{int(self.height)}px;border:0;border-radius:12px;background:#04060c;display:block"></iframe>'
                f'<div style="font:12px system-ui;color:#667;margin-top:4px">{_html.escape(self.url.split("?")[0])}</div></div>')

    def __repr__(self):
        return f"<avsim.live {self.mode} mode, {self.url}>"


def live(run_fn, params, gates=None, watch=None, title=None, height=720, port=None, compare=True, *,
         metrics=None, lang="vi", timeout=20.0, debounce=0.05, mode="auto", gate_summary=None, data=None) -> Live:
    """Start (or reuse) the live viewer for ``run_fn``.

    Args:
        run_fn: ``run_fn(**params) -> log``: a top-level function, or a ``'package.module:function'`` string,
            so it can run in a child process. Lambdas and notebook-defined functions run in a thread instead
            (a warning says so). It may also return the dict that ``run_episode`` returns (its ``log`` is used).
        params: ``{name: Param | Choice | Toggle}``. Names must be valid keyword-argument names.
        gates: ``[Gate(metric, op, threshold, label)]`` shown as pass/fail badges plus one summary
            (no gates: no summary).
        watch: Files, directories or globs to poll every 0.5 s; on change, the next run starts in a fresh
            process (new imports) and the current parameters are re-run automatically.
        title: Page title.
        height: Height in pixels of the notebook iframe.
        port: Fixed port, or ``None`` for a random free one. Calling ``live`` again reuses the running server
            (same URL, same tab) unless a different port is requested.
        compare: Keep the previous run as a ghost next to the new one.
        metrics: Optional ``{name: Metric(label, unit, higher_is_better, digits)}`` for metrics the viewer does not know.
        lang: ``"vi"`` (default) or ``"en"`` for server messages and the viewer text.
        timeout: Seconds a run may take before it is killed (process mode) or abandoned (thread mode).
        debounce: Seconds the server waits for a newer request before starting a run.
        mode: ``"auto"``, ``"process"`` or ``"thread"``.
        gate_summary: ``{"pass": str, "fail": str}`` headline labels for the gates summary, or ``None`` (default)
            for neutral wording ("Đạt cả N ngưỡng" / "Chưa đạt k/N ngưỡng"; English via ``lang``). Pass
            ``{"pass": "Đủ điều kiện nộp", "fail": "Chưa đủ điều kiện nộp"}`` only when the gates really are the
            submission gates.
        data: Optional folder of ONCE-style sequences. The same server then also serves it read-only
            (``/data/manifest.json`` and the listed files, token required) and the page mounts the viewer with
            ``dataset: {url, token}`` as well as ``live``, so real data and live results share one tab.

    Returns:
        A :class:`Live` handle (``.url``, ``.stop()``, ``.rerun()``, ``.last_log``, ``.history``, ``.save_config(path)``).

    Raises:
        ValueError: bad specs.
        LiveError: ``mode="process"`` but ``run_fn`` cannot run in a child process.
    """
    global _SERVER
    with _GLOBAL:
        srv = _SERVER
        if srv is not None and (srv.stopped or (port not in (None, srv.port))):
            srv.stop()
            srv = None
        created = srv is None
        if created:
            srv = _LiveServer(port or 0)
            _SERVER = srv
        try:
            srv.configure(run_fn, params, gates, metrics, watch, title, height, compare, lang, timeout, debounce, mode, gate_summary, data)
        except BaseException:
            if created:
                srv.stop()
                _SERVER = None
            raise
    h = Live(srv, height)
    print(_t(lang, "started" if created else "reconf", url=h.url), flush=True)
    return h


@atexit.register
def _shutdown():
    s = _SERVER
    if s is not None:
        try:
            s.stop()
        except Exception:  # noqa: BLE001
            pass


# ----------------------------------------------------------------------------------------------- command line
def _specs_from_json(obj) -> dict:
    out = {}
    for k, v in obj.items():
        out[k] = v
    return _norm_params(out)


def main(argv=None) -> int:
    """``python -m avsim.live module:function [--params JSON|@file] [--watch FILE ...]``."""
    import argparse
    ap = argparse.ArgumentParser(prog="python -m avsim.live", description="Live viewer for a run function (see docs/live.md).")
    ap.add_argument("target", help="module:function that returns a log")
    ap.add_argument("--params", help="parameter specs as JSON or @file.json: {\"kp\": {\"min\":0,\"max\":2,\"step\":0.01,\"default\":0.3}}. "
                                     "Default: the module's PARAMS dict")
    ap.add_argument("--gates", help="gates as JSON or @file.json: [{\"metric\":\"collision\",\"op\":\"==\",\"threshold\":false}]. Default: the module's GATES")
    ap.add_argument("--gate-summary", help="gate summary labels as JSON or @file.json: {\"pass\":\"...\",\"fail\":\"...\"}. Default: the module's GATE_SUMMARY, else neutral wording")
    ap.add_argument("--watch", nargs="*", default=None, help="files, directories or globs to reload on change (default: the module's WATCH)")
    ap.add_argument("--title")
    ap.add_argument("--port", type=int)
    ap.add_argument("--timeout", type=float, default=20.0)
    ap.add_argument("--lang", choices=sorted(_MSG), default="vi")
    ap.add_argument("--no-open", action="store_true", help="do not open a browser tab")
    a = ap.parse_args(argv)
    sys.path.insert(0, os.getcwd())

    def read(s):
        return json.loads(Path(s[1:]).read_text(encoding="utf-8") if s.startswith("@") else s)
    modname = a.target.partition(":")[0]
    mod = importlib.import_module(modname)
    specs = _specs_from_json(read(a.params)) if a.params else getattr(mod, "PARAMS", None)
    if not specs:
        ap.error("no parameter specs: pass --params or define PARAMS = {...} in the module")
    gates = read(a.gates) if a.gates else getattr(mod, "GATES", None)
    watch = a.watch if a.watch is not None else getattr(mod, "WATCH", None)
    gate_summary = read(a.gate_summary) if a.gate_summary else getattr(mod, "GATE_SUMMARY", None)
    lv = live(a.target, specs, gates=gates, gate_summary=gate_summary, watch=watch, title=a.title or getattr(mod, "TITLE", None), port=a.port, timeout=a.timeout, lang=a.lang,
              metrics=getattr(mod, "METRICS", None))
    lv.wait(open_browser=not a.no_open)
    return 0


if __name__ == "__main__":
    # run the canonical module, so that ``Param`` in a user's PARAMS is the same class this process checks against
    from avsim.live import main as _main
    raise SystemExit(_main())
