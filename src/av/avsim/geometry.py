"""Small 2D geometry helpers: angles and oriented rectangles."""
from __future__ import annotations

import math

import numpy as np

__all__ = ["wrap_angle", "rect_corners", "rects_overlap", "rect_distance", "ray_hits_rect"]


def wrap_angle(a):
    """Wrap an angle (scalar or array, radians) to ``[-pi, pi)``."""
    r = (np.asarray(a, dtype=float) + math.pi) % (2 * math.pi) - math.pi
    return float(r) if r.ndim == 0 else r


def rect_corners(x, y, yaw, length, width):
    """Corners of an oriented rectangle centred at ``(x, y)``.

    Returns:
        List of four ``(x, y)`` tuples, counter-clockwise.
    """
    c, s = math.cos(yaw), math.sin(yaw)
    hl, hw = length / 2.0, width / 2.0
    return [(x + c * a - s * b, y + s * a + c * b) for a, b in ((hl, hw), (-hl, hw), (-hl, -hw), (hl, -hw))]


def _axes(poly):
    out = []
    for i in range(4):
        x0, y0 = poly[i]
        x1, y1 = poly[(i + 1) % 4]
        ex, ey = x1 - x0, y1 - y0
        n = math.hypot(ex, ey)
        out.append((-ey / n, ex / n))
    return out


def rects_overlap(a, b) -> bool:
    """True if two rectangles (each a list of 4 corners) overlap (SAT test)."""
    for ax, ay in _axes(a)[:2] + _axes(b)[:2]:
        pa = [p[0] * ax + p[1] * ay for p in a]
        pb = [p[0] * ax + p[1] * ay for p in b]
        if max(pa) < min(pb) or max(pb) < min(pa):
            return False
    return True


def _pt_seg(px, py, x0, y0, x1, y1):
    dx, dy = x1 - x0, y1 - y0
    l2 = dx * dx + dy * dy
    t = 0.0 if l2 == 0 else max(0.0, min(1.0, ((px - x0) * dx + (py - y0) * dy) / l2))
    return math.hypot(px - (x0 + t * dx), py - (y0 + t * dy))


def rect_distance(a, b) -> float:
    """Minimum distance between two rectangles (0 if they overlap)."""
    if rects_overlap(a, b):
        return 0.0
    best = 1e9
    for P, Q in ((a, b), (b, a)):
        for px, py in P:
            for i in range(4):
                x0, y0 = Q[i]
                x1, y1 = Q[(i + 1) % 4]
                best = min(best, _pt_seg(px, py, x0, y0, x1, y1))
    return best


def ray_hits_rect(ox, oy, tx, ty, rect) -> bool:
    """Does the segment from ``(ox, oy)`` to ``(tx, ty)`` cross the rectangle?"""
    xs = [p[0] for p in rect]
    ys = [p[1] for p in rect]
    if max(xs) < min(ox, tx) or min(xs) > max(ox, tx) or max(ys) < min(oy, ty) or min(ys) > max(oy, ty):
        return False
    for i in range(4):
        x0, y0 = rect[i]
        x1, y1 = rect[(i + 1) % 4]
        d = (tx - ox) * (y1 - y0) - (ty - oy) * (x1 - x0)
        if abs(d) < 1e-12:
            continue
        u = ((x0 - ox) * (y1 - y0) - (y0 - oy) * (x1 - x0)) / d
        v = ((x0 - ox) * (ty - oy) - (y0 - oy) * (tx - ox)) / d
        if 0.0 <= u <= 1.0 and 0.0 <= v <= 1.0:
            return True
    return False
