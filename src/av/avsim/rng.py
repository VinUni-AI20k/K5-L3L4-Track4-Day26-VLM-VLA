"""Deterministic random numbers.

Every random draw in avsim comes from a named *stream*:

    rng = make_rng(seed, "lidar", frame_index)

The pair ``(seed, stream names)`` is hashed with SHA-256 into the entropy of a
NumPy ``PCG64`` bit generator, so adding a new draw in one subsystem never
shifts the numbers seen by another. Gaussian samples are produced with our own
Box-Muller transform on top of ``Generator.random()`` (uniform doubles are the
most stable part of NumPy's API across versions), so a run is reproducible
across NumPy versions as long as the bit generator is unchanged.
"""
from __future__ import annotations

import hashlib
import math

import numpy as np

__all__ = ["seed_from_string", "derive_seed", "make_rng", "Stream"]


def seed_from_string(text: str) -> int:
    """Turn any string into a 64-bit integer seed using SHA-256.

    Args:
        text: Any string, for example ``"MY-PREFIX:SESSION:ID"``.

    Returns:
        The first 8 bytes of ``sha256(text)`` as a non-negative integer.
    """
    return int.from_bytes(hashlib.sha256(text.encode("utf-8")).digest()[:8], "big")


def derive_seed(*parts) -> int:
    """Hash several values (ints or strings) into one 64-bit seed.

    Args:
        *parts: Values mixed in order, joined with ``":"``.

    Returns:
        A 64-bit non-negative integer.
    """
    return seed_from_string(":".join(str(p) for p in parts))


class Stream:
    """A random stream with the few distributions avsim needs.

    Args:
        gen: The underlying ``numpy.random.Generator``.
    """

    def __init__(self, gen: np.random.Generator):
        self.gen = gen

    def uniform(self, lo: float = 0.0, hi: float = 1.0, size=None):
        """Uniform samples in ``[lo, hi)``."""
        return lo + (hi - lo) * self.gen.random(size)

    def normal(self, sigma: float = 1.0, size=None, mu: float = 0.0):
        """Normal samples via Box-Muller (independent of NumPy's ziggurat).

        Args:
            sigma: Standard deviation (scalar or array broadcastable to ``size``).
            size: Output shape or ``None`` for a scalar.
            mu: Mean.
        """
        shape = () if size is None else (size if isinstance(size, tuple) else (size,))
        u1 = 1.0 - self.gen.random(shape)  # (0, 1]
        u2 = self.gen.random(shape)
        z = np.sqrt(-2.0 * np.log(u1)) * np.cos(2.0 * math.pi * u2)
        out = mu + sigma * z
        return float(out) if size is None else out

    def random(self, size=None):
        """Uniform samples in ``[0, 1)``."""
        return self.gen.random(size)

    def poisson(self, lam: float) -> int:
        """Poisson sample (Knuth's method, fine for small ``lam``)."""
        limit, k, p = math.exp(-lam), 0, 1.0
        while True:
            p *= float(self.gen.random())
            if p <= limit:
                return k
            k += 1

    def integers(self, lo: int, hi: int):
        """Integer in ``[lo, hi)``."""
        return int(lo + math.floor(self.gen.random() * (hi - lo)))

    def choice(self, items):
        """Pick one element of a sequence."""
        return items[self.integers(0, len(items))]


def make_rng(seed: int, *stream) -> Stream:
    """Create an independent random stream.

    Args:
        seed: Integer seed (any size).
        *stream: Names or indices that identify the stream, for example
            ``("radar", 12)``.

    Returns:
        A :class:`Stream`.
    """
    h = hashlib.sha256((str(int(seed)) + "|" + "|".join(str(s) for s in stream)).encode()).digest()
    words = [int.from_bytes(h[i:i + 4], "big") for i in range(0, 32, 4)]
    return Stream(np.random.Generator(np.random.PCG64(np.random.SeedSequence(words))))
