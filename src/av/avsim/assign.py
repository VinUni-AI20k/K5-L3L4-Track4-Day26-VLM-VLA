"""Optimal assignment (Hungarian algorithm).

Uses ``scipy.optimize.linear_sum_assignment`` when SciPy is installed and a
NumPy-only implementation otherwise, so avsim itself needs only NumPy.
"""
from __future__ import annotations

import numpy as np

__all__ = ["linear_sum_assignment", "hungarian_numpy"]


def hungarian_numpy(cost):
    """Minimum-cost assignment, NumPy only (Jonker-Volgenant style potentials).

    Args:
        cost: Array ``(n, m)`` of finite costs (rectangular allowed).

    Returns:
        ``(rows, cols)`` index arrays sorted by row, like SciPy.
    """
    c = np.asarray(cost, float)
    n, m = c.shape
    transposed = n > m
    if transposed:
        c = c.T
        n, m = m, n
    INF = float("inf")
    u = np.zeros(n + 1)
    v = np.zeros(m + 1)
    p = np.zeros(m + 1, dtype=int)
    way = np.zeros(m + 1, dtype=int)
    for i in range(1, n + 1):
        p[0] = i
        j0 = 0
        minv = np.full(m + 1, INF)
        used = np.zeros(m + 1, dtype=bool)
        while True:
            used[j0] = True
            i0 = p[j0]
            free = ~used[1:]
            cur = c[i0 - 1] - u[i0] - v[1:]
            upd = free & (cur < minv[1:])
            minv[1:][upd] = cur[upd]
            way[1:][upd] = j0
            cand = np.where(free, minv[1:], INF)
            j1 = int(np.argmin(cand)) + 1
            delta = cand[j1 - 1]
            for j in range(m + 1):
                if used[j]:
                    u[p[j]] += delta
                    v[j] -= delta
                else:
                    minv[j] -= delta
            j0 = j1
            if p[j0] == 0:
                break
        while True:
            j1 = way[j0]
            p[j0] = p[j1]
            j0 = j1
            if j0 == 0:
                break
    rows, cols = [], []
    for j in range(1, m + 1):
        if p[j]:
            rows.append(p[j] - 1)
            cols.append(j - 1)
    rows, cols = np.array(rows, dtype=int), np.array(cols, dtype=int)
    if transposed:
        rows, cols = cols, rows
    o = np.argsort(rows)
    return rows[o], cols[o]


try:  # pragma: no cover - depends on environment
    from scipy.optimize import linear_sum_assignment as _lsa

    def linear_sum_assignment(cost):
        """Minimum-cost assignment (SciPy if available, else NumPy fallback).

        Args:
            cost: Array ``(n, m)``.

        Returns:
            ``(rows, cols)`` index arrays.
        """
        c = np.asarray(cost, float)
        if c.size == 0:
            return np.array([], int), np.array([], int)
        return _lsa(c)
except Exception:  # pragma: no cover
    def linear_sum_assignment(cost):
        """Minimum-cost assignment (NumPy fallback)."""
        c = np.asarray(cost, float)
        if c.size == 0:
            return np.array([], int), np.array([], int)
        return hungarian_numpy(c)
