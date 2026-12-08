"""Real (or synthetic) ONCE-style driving data: loading, odometry, tracking, prediction,
a classical detection pipeline and planning on occupancy grids. NumPy only (SciPy, if
installed, only speeds up nearest-neighbour queries).

The algorithms mirror the JavaScript modules in ``src/data``, ``src/perception`` and
``src/planning`` and give the same numbers within float tolerance (checked by tests).
Frames: everything is in the vehicle frame (x forward, y left, z up) unless stated;
see :mod:`avsim.realdata.once`. The user is responsible for respecting the licence of
any dataset they load; nothing is uploaded.

Typical use::

    from avsim import realdata as rd
    seq = rd.load_sequence("/path/to/sequences", which="sequence_01")
    poses = rd.estimate_poses(seq)["poses"]
    tr = rd.track([{"t": f["t"], "boxes": f["labels"]} for f in seq], poses=poses)
    scores = rd.evaluate_predictions(tr)
"""
from .discover import Sequence, discover_sequences, list_files, load_sequence  # noqa: F401
from .icp import Odometry, estimate_poses, to_vehicle, to_world  # noqa: F401
from .once import (box_to_sensor, box_to_vehicle, detect_axes, parse_bin, parse_calib, parse_labels,  # noqa: F401
                   points_to_vehicle, resolve_axes)
from .perception import evaluate_detections, fit_lshape, iou_bev, points_in_box, run_pipeline, visible_labels  # noqa: F401
from .planning import Grid, follow_path, frenet_plan, hybrid_astar, min_clearance, reference_line, smooth_path  # noqa: F401
from .project import make_camera, project_box, project_point, project_points  # noqa: F401
from .serve import serve  # noqa: F401
from .tracking import Tracker, evaluate_predictions, motion_state, predict_at, predict_path, track_sequence  # noqa: F401

track = track_sequence
predict = predict_path
pipeline = run_pipeline


def evaluate(tracked, **kw):
    """Alias of :func:`evaluate_predictions`."""
    return evaluate_predictions(tracked, **kw)
