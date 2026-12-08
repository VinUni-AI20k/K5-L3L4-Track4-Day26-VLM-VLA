"""Detections made outside av-sim: load 3D/2D files, fuse them, check them without labels.

Short names for :mod:`avsim.realdata.detections`, :mod:`avsim.realdata.fusion` and :mod:`avsim.realdata.selfcheck`::

    from avsim import detections as dt
    d3 = dt.load("prelabel.json", stamps=lidar_stamps)        # 3D boxes, vehicle frame
    d2 = dt.load_2d("yolo_2d.json")                            # 2D boxes per camera
    out = dt.fuse(frames, cameras=cams, poses=poses)           # late fusion, per-step stats
    report = dt.self_check([{"t": f["t"], "boxes": b["boxes"]} for f, b in zip(frames, out["frames"])], poses=poses)

See ``docs/detections.md``.
"""
from .realdata.detections import (CLASS_NAMES, align_to_stamps, class_id, format_detections_2d, format_detections_3d,  # noqa: F401
                                  image_rect, load_detections_2d, load_detections_3d, merge_riders, parse_frame_name,
                                  simulate_detections_2d, simulate_detections_3d)
from .realdata.fusion import (CLASS_SIZES, FUSION_DEFAULTS, cameras_from_calib, fix_yaw_by_motion, fuse, fuse_frame,  # noqa: F401
                              match_boxes, track_motion)
from .realdata.selfcheck import evaluate, self_check  # noqa: F401

load = load_detections_3d
load_3d = load_detections_3d
load_2d = load_detections_2d
