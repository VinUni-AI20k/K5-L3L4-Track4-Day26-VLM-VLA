"""Bit-compatible port of the JavaScript core RNG (``src/core/rng.js``).

``hash_seed`` mirrors ``hashSeed`` (FNV-1a style mixing) and :class:`JsRng`
mirrors ``Rng`` (mulberry32 + Box-Muller with a spare), so that the synthetic
sequence generator and RANSAC draw exactly the same numbers in Python and in
the browser. Block helpers (:meth:`JsRng.uniforms`, :meth:`JsRng.gaussians`)
are vectorised with NumPy but consume the stream in the same order as
repeated scalar calls.
"""
from __future__ import annotations

import math

import numpy as np

__all__ = ["hash_seed", "JsRng"]

_M32 = 0xFFFFFFFF


def _imul(a: int, b: int) -> int:
    return (a * b) & _M32


def hash_seed(*parts) -> int:
    """Same as ``hashSeed`` in JavaScript: mix strings/numbers into a uint32."""
    h = 2166136261
    for p in parts:
        s = _js_str(p)
        for ch in s:
            h ^= ord(ch)
            h = _imul(h, 16777619)
        h ^= 0x9E3779B9
        h = _imul(h ^ (h >> 15), 2246822507)
    return h & _M32


def _js_str(p) -> str:
    if isinstance(p, bool):
        return "true" if p else "false"
    if isinstance(p, float) and p.is_integer():
        return str(int(p))
    return str(p)


class JsRng:
    """mulberry32 generator identical to the JavaScript ``Rng``.

    Args:
        seed: Any number or string (hashed with :func:`hash_seed`).
    """

    def __init__(self, seed=1):
        self.state = hash_seed(seed) or 1
        self._spare = None

    def next(self) -> float:
        """Uniform double in [0, 1)."""
        self.state += 0x6D2B79F5
        t = self.state & _M32
        t = _imul(t ^ (t >> 15), t | 1)
        t ^= (t + _imul(t ^ (t >> 7), t | 61)) & _M32
        return ((t ^ (t >> 14)) & _M32) / 4294967296.0

    def uniforms(self, m: int) -> np.ndarray:
        """``m`` uniforms, the same as ``m`` calls of :meth:`next` (vectorised)."""
        if m <= 0:
            return np.zeros(0)
        k = np.arange(1, m + 1, dtype=np.uint64)
        st = (np.uint64(self.state) + k * np.uint64(0x6D2B79F5))
        self.state += m * 0x6D2B79F5
        M = np.uint64(_M32)
        t = st & M
        t = ((t ^ (t >> np.uint64(15))) * (t | np.uint64(1))) & M
        t = t ^ ((t + (((t ^ (t >> np.uint64(7))) * (t | np.uint64(61))) & M)) & M)
        t = (t ^ (t >> np.uint64(14))) & M
        return t.astype(np.float64) / 4294967296.0

    def gauss(self, mu: float = 0.0, sigma: float = 1.0) -> float:
        """Normal sample (Box-Muller with a cached spare, as in JavaScript)."""
        if self._spare is not None:
            s = self._spare
            self._spare = None
            return mu + sigma * s
        u = 0.0
        while u == 0.0:
            u = self.next()
        v = self.next()
        r = math.sqrt(-2.0 * math.log(u))
        self._spare = r * math.sin(2 * math.pi * v)
        return mu + sigma * r * math.cos(2 * math.pi * v)

    def gaussians(self, m: int, sigma: float = 1.0) -> np.ndarray:
        """``m`` normals, the same as ``m`` calls of :meth:`gauss` (vectorised)."""
        out = np.empty(m)
        i = 0
        if m and self._spare is not None:
            out[0] = sigma * self._spare
            self._spare = None
            i = 1
        rest = m - i
        pairs = (rest + 1) // 2
        if pairs:
            u = self.uniforms(2 * pairs)
            uu, vv = u[0::2], u[1::2]
            if np.any(uu == 0.0):  # astronomically rare: fall back to scalar draws
                self.state -= 2 * pairs * 0x6D2B79F5
                for k in range(i, m):
                    out[k] = self.gauss(0.0, sigma)
                return out
            r = np.sqrt(-2.0 * np.log(uu))
            c = r * np.cos(2 * np.pi * vv)
            s = r * np.sin(2 * np.pi * vv)
            seq = np.empty(2 * pairs)
            seq[0::2], seq[1::2] = c, s
            out[i:] = sigma * seq[:rest]
            if rest % 2 == 1:
                self._spare = float(s[-1])
        return out
