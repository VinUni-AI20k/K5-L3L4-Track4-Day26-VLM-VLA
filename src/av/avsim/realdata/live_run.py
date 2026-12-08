"""Live loop on real data: your ``detect`` / ``track`` / ``predict`` file, re-run on every save.

Command line::

    python -m avsim.realdata.live_run /path/to/sequences my_detector.py [--seq sequence_01] [--lang vi] [--no-open]

Function API::

    from avsim.realdata.live_run import live_realdata
    lv = live_realdata("/path/to/sequences", "my_detector.py")
    lv.wait()                     # scripts; in a notebook make ``lv`` the last expression of a cell

One local server (``avsim.live``, ``127.0.0.1`` only, random token) serves the viewer page, the data
folder (read-only, the listed files only) and the live protocol. Your file runs in a child process with a
timeout, as in every live session; saving it re-runs with the current panel values. The panel offers:
scope (one frame, a 5 s window, the whole sequence), the frame, a sensor-fault preset and the detector
(yours, the reference pipeline or the labels). Scores and the overlay format are described in
``docs/live.md`` ("Real data").
"""
from __future__ import annotations

import argparse
import functools
import os
import sys
import warnings

from ..faults import PRESET_ORDER
from ..live import Choice, Gate, Metric, Param, live
from .discover import discover_sequences, list_files
from .live_eval import load_user_module, run_job, user_stages

__all__ = ["live_realdata", "realdata_params", "REALDATA_METRICS", "main"]

_PRESET_LABELS = {
    "en": {"clear": "Clear", "fog": "Fog", "heavy_rain": "Heavy rain", "bad_calib_2deg": "Bad calibration 2 deg", "dead_front_camera": "Dead front camera"},
    "vi": {"clear": "Trời quang", "fog": "Sương mù", "heavy_rain": "Mưa to", "bad_calib_2deg": "Lệch hiệu chuẩn 2 độ", "dead_front_camera": "Hỏng camera trước"},
}
_TEXT = {
    "en": {"scope": "Run on", "frame": "One frame", "window": "Frame + next 5 s", "sequence": "Whole sequence", "frame_p": "Frame",
           "faults": "Sensor faults", "detector": "Detector", "yours": "Your detect()", "pipeline": "Reference pipeline", "labels": "Labels (perfect)",
           "h_scope": "Tracking and prediction scores need more than one frame.", "h_faults": "Applied to the LiDAR points before your code sees them.",
           "title": "av-sim live: real data"},
    "vi": {"scope": "Chạy trên", "frame": "Một khung", "window": "Khung này + 5 s sau", "sequence": "Cả sequence", "frame_p": "Khung",
           "faults": "Lỗi cảm biến", "detector": "Bộ phát hiện", "yours": "detect() của bạn", "pipeline": "Pipeline tham chiếu", "labels": "Nhãn (hoàn hảo)",
           "h_scope": "Điểm tracking và dự đoán cần nhiều hơn một khung.", "h_faults": "Áp lên điểm LiDAR trước khi code của bạn nhận.",
           "title": "av-sim live: dữ liệu thật"},
}

#: Metric display info for the viewer (labels in English; the viewer shows them as given).
REALDATA_METRICS = {
    "mean_iou": Metric("Mean BEV IoU", "", True, 2), "det_fp": Metric("False detections", "", False, 0),
    "det_fn": Metric("Missed objects", "", False, 0), "detect_ms": Metric("detect() time / frame", "ms", False, 0),
    "frames_run": Metric("Frames run", "", None, 0), "fragmentations": Metric("Fragmentations", "", False, 0),
    "n_paths": Metric("Paths scored", "", None, 0),
}


def _sequence_info(folder, which):
    seqs = discover_sequences(list_files(folder))
    if not seqs:
        raise FileNotFoundError(f"no sequence found under {folder}")
    if isinstance(which, str):
        match = [s for s in seqs if s["name"] == which or s["root"] == which]
        if not match:
            raise KeyError(f"{which} not in {[s['name'] for s in seqs]}")
        return match[0]
    return seqs[which]


def realdata_params(n_frames: int, has_detect: bool, lang: str = "en", has_detections: bool = False, has_2d: bool = False) -> dict:
    """Panel controls for a sequence of ``n_frames`` frames."""
    T = _TEXT.get(lang, _TEXT["en"])
    P = _PRESET_LABELS.get(lang, _PRESET_LABELS["en"])
    det = [("yours", T["yours"])] if has_detect else []
    ext = ([("pointpillars", "Detections file (3D)")] if has_detections else []) + ([("fusion", "3D file + 2D file (fusion)")] if has_detections and has_2d else [])
    return {
        "scope": Choice([("frame", T["frame"]), ("window", T["window"]), ("sequence", T["sequence"])], "frame", hint=T["h_scope"], label=T["scope"]),
        "frame": Param(0, max(1, n_frames - 1), 1, 0, label=T["frame_p"]),
        "faults": Choice([(p, P[p]) for p in PRESET_ORDER], "clear", hint=T["h_faults"], label=T["faults"]),
        "detector": Choice(det + ext + [("pipeline", T["pipeline"]), ("labels", T["labels"])], "yours" if has_detect else "pipeline", label=T["detector"]),
    }


def live_realdata(folder, user_file, which=0, *, lang="en", timeout=120.0, port=None, gates=None, seed=1, title=None, serve_data=True, detections=None, detections2d=None):
    """Start the live loop for ``user_file`` on the sequence ``which`` under ``folder``.

    Args:
        folder: A sequence folder or a parent of several (ONCE-style layout, see ``docs/realdata.md``).
        user_file: Your ``.py`` file defining any of ``detect(points)``, ``track(dets, t)``, ``predict(tracks)``.
        which: Sequence index or name.
        lang: ``"en"`` or ``"vi"`` (panel and messages).
        timeout: Seconds a run may take (a whole sequence of a slow detector takes a while).
        port: Fixed port or None.
        gates: Optional ``[Gate(...)]`` on the metrics (e.g. ``Gate("recall", ">=", 0.6)``).
        seed: Seed of the sensor faults.
        title: Page title.
        serve_data: Also serve the folder so the viewer shows the points and images (default True).
        detections: Optional 3D detections file (for example PointPillars output) adding the "Detections file" detector.
        detections2d: Optional 2D (YOLO-style) file; with ``detections`` it adds the "fusion" detector.

    Returns:
        The :class:`avsim.live.Live` handle.
    """
    folder = os.path.abspath(os.fspath(folder))
    user_file = os.path.abspath(os.fspath(user_file))
    info = _sequence_info(folder, which)
    stages = user_stages(load_user_module(user_file))
    if not (stages["detect"] or stages["track"] or stages["predict"]):
        raise ValueError(f"{os.path.basename(user_file)} defines none of detect(points), track(dets, t), predict(tracks)")
    if not any(f.get("labels") for f in info["frames"]):
        warnings.warn(f"no label files found for {info['name']}: scores will be empty. Pass the folder that holds both the data and "
                      "the labels (for example the parent of 'Data' and 'Labels' folders).", RuntimeWarning, stacklevel=2)
    run = functools.partial(run_job, folder=folder, user_file=user_file, which=which if isinstance(which, str) else info["name"], seed=seed,
                            detections=detections, detections2d=detections2d)
    return live(run, realdata_params(len(info["frames"]), stages["detect"], lang, detections is not None, detections2d is not None), gates=gates, watch=[user_file],
                title=title or _TEXT.get(lang, _TEXT["en"])["title"], metrics=REALDATA_METRICS, lang=lang, timeout=timeout, port=port,
                mode="process", data=folder if serve_data else None)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="python -m avsim.realdata.live_run", description="Live loop: your detect/track/predict on real data.")
    ap.add_argument("folder", help="sequence folder or a parent of several")
    ap.add_argument("user_file", help="your .py file (detect / track / predict)")
    ap.add_argument("--seq", default=None, help="sequence name or index (default: the first)")
    ap.add_argument("--lang", default="en", choices=["en", "vi"])
    ap.add_argument("--port", type=int, default=None)
    ap.add_argument("--timeout", type=float, default=120.0)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--min-recall", type=float, default=None, help="add a gate recall >= value")
    ap.add_argument("--no-data", action="store_true", help="do not serve the data folder to the viewer")
    ap.add_argument("--no-open", action="store_true")
    a = ap.parse_args(argv)
    which = 0 if a.seq is None else (int(a.seq) if a.seq.isdigit() else a.seq)
    gates = [Gate("recall", ">=", a.min_recall, f"Recall >= {a.min_recall}")] if a.min_recall is not None else None
    lv = live_realdata(a.folder, a.user_file, which, lang=a.lang, timeout=a.timeout, port=a.port, gates=gates, seed=a.seed, serve_data=not a.no_data)
    lv.wait(open_browser=not a.no_open)
    return 0


if __name__ == "__main__":
    sys.exit(main())
