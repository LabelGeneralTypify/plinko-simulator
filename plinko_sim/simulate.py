"""Monte Carlo drops. Three samplers that give the same slot distribution."""

from __future__ import annotations

import numpy as np

from .model import check_rows

METHODS = ("bits", "rows", "binomial")
DEFAULT_CHUNK = 1_000_000

_POP8 = np.array([bin(i).count("1") for i in range(256)], dtype=np.uint8)


def _popcount(x: np.ndarray) -> np.ndarray:
    if hasattr(np, "bitwise_count"):  # NumPy 2.0+
        return np.bitwise_count(x).astype(np.int64)
    x = x.astype(np.uint32)
    return (_POP8[x & 0xFF] + _POP8[(x >> 8) & 0xFF]).astype(np.int64)


def drop_chunk(rng: np.random.Generator, rows: int, n: int,
               p_right: float = 0.5, method: str = "bits") -> np.ndarray:
    """Return the slot index (0..rows) of n balls.

    bits      one random integer per ball, each of its `rows` bits is a bounce
              (right when the bit is 1). Fair board only.
    rows      one uniform float per peg row, right when it is below p_right.
    binomial  NumPy's binomial sampler draws the number of right bounces directly.
    """
    check_rows(rows)
    if method == "bits":
        if p_right != 0.5:
            raise ValueError("the bits method only models a fair board, use rows or binomial")
        return _popcount(rng.integers(0, 1 << rows, size=n, dtype=np.uint32))
    if method == "rows":
        return (rng.random((n, rows)) < p_right).sum(axis=1, dtype=np.int64)
    if method == "binomial":
        return rng.binomial(rows, p_right, size=n).astype(np.int64)
    raise ValueError(f"method must be one of {METHODS}, got {method!r}")


def simulate(rows: int, drops: int, seed: int | None = 0, p_right: float = 0.5,
             method: str = "bits", chunk: int = DEFAULT_CHUNK,
             keep_slots: bool = False) -> tuple[np.ndarray, np.ndarray | None]:
    """Drop `drops` balls in chunks. Returns slot counts and, optionally, every slot."""
    if drops < 1:
        raise ValueError("drops must be at least 1")
    rng = np.random.default_rng(seed)
    counts = np.zeros(rows + 1, dtype=np.int64)
    kept = [] if keep_slots else None
    left = drops
    while left:
        n = min(chunk, left)
        slots = drop_chunk(rng, rows, n, p_right, method)
        counts += np.bincount(slots, minlength=rows + 1)
        if kept is not None:
            kept.append(slots.astype(np.uint8))
        left -= n
    return counts, (np.concatenate(kept) if kept is not None else None)
