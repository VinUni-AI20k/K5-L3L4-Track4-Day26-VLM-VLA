"""Minimum-cost assignment (same algorithm as ``src/core/hungarian.js``)."""
from __future__ import annotations

import math

__all__ = ["hungarian"]


def hungarian(cost, gate: float = math.inf):
    """Solve the (rectangular) assignment problem; pairs with cost >= gate or non-finite are dropped.

    Args:
        cost: Sequence of rows (list of lists or a 2D array).
        gate: Forbidden threshold.

    Returns:
        dict ``{row_to_col, col_to_row, pairs, total}`` (-1 when unassigned).
    """
    R = len(cost)
    C = len(cost[0]) if R else 0
    row_to_col, col_to_row = [-1] * R, [-1] * C
    if not R or not C:
        return {"row_to_col": row_to_col, "col_to_row": col_to_row, "pairs": [], "total": 0.0}
    cost = [[float(v) for v in row] for row in cost]
    transpose = R > C
    n, m = (C, R) if transpose else (R, C)
    max_finite = 0.0
    for i in range(R):
        for j in range(C):
            v = cost[i][j]
            if math.isfinite(v) and v < gate and abs(v) > max_finite:
                max_finite = abs(v)
    BIG = (max_finite + 1) * (n + 1) * 10

    def a(i, j):
        v = cost[j][i] if transpose else cost[i][j]
        return v if (math.isfinite(v) and v < gate) else BIG

    u = [0.0] * (n + 1)
    v = [0.0] * (m + 1)
    p = [0] * (m + 1)
    way = [0] * (m + 1)
    for i in range(1, n + 1):
        p[0] = i
        j0 = 0
        minv = [math.inf] * (m + 1)
        used = [False] * (m + 1)
        while True:
            used[j0] = True
            i0 = p[j0]
            delta, j1 = math.inf, 0
            for j in range(1, m + 1):
                if used[j]:
                    continue
                cur = a(i0 - 1, j - 1) - u[i0] - v[j]
                if cur < minv[j]:
                    minv[j] = cur
                    way[j] = j0
                if minv[j] < delta:
                    delta, j1 = minv[j], j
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
            if not j0:
                break
    for j in range(1, m + 1):
        if not p[j]:
            continue
        r, c = (j - 1, p[j] - 1) if transpose else (p[j] - 1, j - 1)
        val = cost[r][c]
        if not (math.isfinite(val) and val < gate):
            continue
        row_to_col[r] = c
        col_to_row[c] = r
    pairs = [(r, row_to_col[r]) for r in range(R) if row_to_col[r] >= 0]
    return {"row_to_col": row_to_col, "col_to_row": col_to_row, "pairs": pairs, "total": float(sum(cost[r][c] for r, c in pairs))}
