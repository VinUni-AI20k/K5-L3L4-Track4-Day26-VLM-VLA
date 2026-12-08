"""Camera geometry, HSV colour detector and RGB-D centre estimate (sensors only, no simulator state).

From track4-sim-resources ``labs/arm_perception/{camera,detect,grasp,dataset}.py``, trimmed; ``estimate_post``
added for Day 26 (the blue keep-out post, category 3).
"""
import numpy as np
from PIL import Image
from scipy import ndimage

from . import transforms as tf

CATEGORIES = {1: "red", 2: "green", 3: "blue"}
TABLE_CENTER_XY, TABLE_HALF_XY, TABLE_SURFACE_Z = np.array([.5, 0.]), np.array([.5, .45]), 0.
CUBE_HALF_SIZE, HEIGHT_TOLERANCE_M = .025, .015


def project(points, intrinsics, world_camera):
    points = np.asarray(points, dtype=float)
    cw = tf.inverse(world_camera)
    local = points @ cw[:3, :3].T + cw[:3, 3]
    if np.any(local[..., 2] <= 0):
        raise ValueError("points must lie in front of camera")
    h = local @ np.asarray(intrinsics).T
    return h[..., :2] / h[..., 2, None], local[..., 2]


def back_project(pixels, depth, intrinsics, world_camera):
    pixels, depth = np.asarray(pixels, dtype=float), np.asarray(depth, dtype=float)
    if not np.isfinite(depth).all() or np.any(depth <= 0):
        raise ValueError("depth must be finite and positive")
    rays = np.concatenate([pixels, np.ones((*pixels.shape[:-1], 1))], axis=-1)
    local = (rays @ np.linalg.inv(intrinsics).T) * depth[..., None]
    return local @ world_camera[:3, :3].T + world_camera[:3, 3]


class ColorDetector:
    """Fixed HSV thresholds -> COCO xywh boxes; no labels, depth or simulator state at inference."""

    def predict(self, rgb):
        hsv = np.asarray(Image.fromarray(rgb).convert("HSV"), dtype=float) / 255
        hue, sat, val = np.moveaxis(hsv, -1, 0)
        masks = [(hue < .07) | (hue > .94), (hue > .22) & (hue < .46), (hue > .52) & (hue < .75)]
        out = []
        for category, mask in enumerate(masks, 1):
            labels, _ = ndimage.label(mask & (sat > .18) & (val > .15))
            for label, region in enumerate(ndimage.find_objects(labels), 1):
                if region is None or np.count_nonzero(labels[region] == label) < 9:
                    continue
                y, x = region
                out.append({"category_id": category, "score": 1., "bbox": [x.start, y.start, x.stop - x.start, y.stop - y.start]})
        return out


def _centre_pixel(bbox):
    x, y, w, h = bbox
    return np.array([x + w / 2 - .5, y + h / 2 - .5])


def estimate_center(detection, depth, intrinsics, world_camera, half_size=CUBE_HALF_SIZE):
    """Cube centre from the bbox centre and the depth of its top surface (cube size is a declared prior)."""
    pixel = _centre_pixel(detection["bbox"])
    u, v = np.rint(pixel).astype(int)
    if not (0 <= v < depth.shape[0] and 0 <= u < depth.shape[1]):
        raise ValueError("detection center lies outside depth image")
    return back_project(pixel, depth[v, u], intrinsics, world_camera) - np.array([0., 0., half_size])


def plausible_center(center, half_size=CUBE_HALF_SIZE):
    """Workspace prior on an estimated cube centre: on the table, at resting height."""
    on_table = bool(np.all(np.abs(np.asarray(center[:2]) - TABLE_CENTER_XY) <= TABLE_HALF_XY))
    return on_table and abs(center[2] - (TABLE_SURFACE_Z + half_size)) <= HEIGHT_TOLERANCE_M


def estimate_post(detection, depth, intrinsics, world_camera):
    """Post axis (x, y) and radius from its blue top disc seen from above: centre pixel + depth, radius from
    the bbox half-width at that depth. Returns ``(xy, radius)``."""
    pixel = _centre_pixel(detection["bbox"])
    u, v = np.rint(pixel).astype(int)
    if not (0 <= v < depth.shape[0] and 0 <= u < depth.shape[1]):
        raise ValueError("detection center lies outside depth image")
    z = float(depth[v, u])
    top = back_project(pixel, z, intrinsics, world_camera)
    radius = 0.5 * min(detection["bbox"][2], detection["bbox"][3]) * z / float(intrinsics[0, 0])
    return top[:2], radius
