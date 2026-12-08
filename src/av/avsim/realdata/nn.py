"""Exact 2D nearest-neighbour and radius queries on a uniform grid (NumPy only).

If SciPy is installed, :class:`Grid2D` uses ``scipy.spatial.cKDTree`` for
speed; results are the same (exact nearest within the radius).
"""
from __future__ import annotations

import numpy as np

try:  # optional acceleration
    from scipy.spatial import cKDTree as _KDTree  # type: ignore
except Exception:  # pragma: no cover - depends on the environment
    _KDTree = None

__all__ = ["Grid2D"]


class Grid2D:
    """Point set with exact radius-limited nearest-neighbour queries.

    Args:
        x, y: Coordinates.
        cell: Grid cell size (m) for the NumPy backend.
        use_scipy: Use cKDTree when available (default True).
    """

    def __init__(self, x, y, cell: float = 1.5, use_scipy: bool = True):
        self.x = np.asarray(x, float)
        self.y = np.asarray(y, float)
        self.n = len(self.x)
        self.cell = cell
        self.tree = _KDTree(np.stack([self.x, self.y], 1)) if (use_scipy and _KDTree is not None and self.n) else None
        if self.tree is None:
            ix = np.floor(self.x / cell).astype(np.int64)
            iy = np.floor(self.y / cell).astype(np.int64)
            key = ix * 1_000_003 + iy
            order = np.argsort(key, kind="stable")
            ks = key[order]
            self.ukeys, start, counts = np.unique(ks, return_index=True, return_counts=True)
            mx = int(counts.max()) if len(counts) else 1
            pad = np.full((len(self.ukeys) + 1, mx), -1, dtype=np.int64)  # last row: empty cell
            rows = np.repeat(np.arange(len(self.ukeys)), counts)
            cols = np.arange(len(ks)) - np.repeat(start, counts)
            pad[rows, cols] = order
            self.pad = pad

    def _candidates(self, qx, qy, rad):
        r = int(np.ceil(rad / self.cell))
        cx = np.floor(qx / self.cell).astype(np.int64)
        cy = np.floor(qy / self.cell).astype(np.int64)
        blocks = []
        for dx in range(-r, r + 1):
            for dy in range(-r, r + 1):
                k = (cx + dx) * 1_000_003 + (cy + dy)
                pos = np.searchsorted(self.ukeys, k)
                pos = np.minimum(pos, len(self.ukeys) - 1) if len(self.ukeys) else pos
                hit = (len(self.ukeys) > 0) & (self.ukeys[pos] == k) if len(self.ukeys) else np.zeros(len(k), bool)
                row = np.where(hit, pos, len(self.ukeys))
                blocks.append(self.pad[row])
        return np.concatenate(blocks, axis=1)

    def nearest(self, qx, qy, max_dist: float):
        """Nearest point within ``max_dist`` for each query.

        Returns:
            ``(index (m,) int64 with -1 when none, squared distance (m,))``.
        """
        qx = np.asarray(qx, float)
        qy = np.asarray(qy, float)
        if self.n == 0:
            return np.full(len(qx), -1, np.int64), np.full(len(qx), np.inf)
        if self.tree is not None:
            d, i = self.tree.query(np.stack([qx, qy], 1), k=1, distance_upper_bound=max_dist)
            i = np.where(np.isfinite(d), i, -1).astype(np.int64)
            return i, np.where(np.isfinite(d), d * d, np.inf)
        cand = self._candidates(qx, qy, max_dist)
        valid = cand >= 0
        cc = np.where(valid, cand, 0)
        d2 = (self.x[cc] - qx[:, None]) ** 2 + (self.y[cc] - qy[:, None]) ** 2
        d2 = np.where(valid, d2, np.inf)
        j = np.argmin(d2, axis=1) if d2.shape[1] else np.zeros(len(qx), np.int64)
        best = d2[np.arange(len(qx)), j] if d2.shape[1] else np.full(len(qx), np.inf)
        idx = cc[np.arange(len(qx)), j] if d2.shape[1] else np.full(len(qx), -1)
        ok = best <= max_dist * max_dist
        return np.where(ok, idx, -1).astype(np.int64), np.where(ok, best, np.inf)

    def radius_padded(self, rad: float):
        """Neighbours within ``rad`` of every stored point, as a padded matrix.

        Returns:
            ``(idx (n, K) int64, ok (n, K) bool)``; entries with ``ok == False`` are padding.
        """
        if self.tree is not None:
            lists = self.tree.query_ball_point(np.stack([self.x, self.y], 1), rad)
            K = max((len(v) for v in lists), default=1)
            idx = np.zeros((self.n, max(K, 1)), np.int64)
            ok = np.zeros((self.n, max(K, 1)), bool)
            for i, v in enumerate(lists):
                idx[i, :len(v)] = v
                ok[i, :len(v)] = True
            return idx, ok
        cand = self._candidates(self.x, self.y, rad)
        valid = cand >= 0
        cc = np.where(valid, cand, 0)
        d2 = (self.x[cc] - self.x[:, None]) ** 2 + (self.y[cc] - self.y[:, None]) ** 2
        return cc, valid & (d2 <= rad * rad)
