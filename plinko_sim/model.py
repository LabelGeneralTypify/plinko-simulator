"""Exact model of a Plinko board: binomial slot odds and teaching multiplier strips."""

from __future__ import annotations

import math

import numpy as np

MIN_ROWS = 8
MAX_ROWS = 16
RISKS = ("low", "medium", "high")
TARGET_RETURN = 0.99


def check_rows(rows: int) -> int:
    if not MIN_ROWS <= rows <= MAX_ROWS:
        raise ValueError(f"rows must be between {MIN_ROWS} and {MAX_ROWS}, got {rows}")
    return rows


def paths(rows: int) -> np.ndarray:
    """Number of left/right paths that end in each slot: C(rows, k)."""
    return np.array([math.comb(rows, k) for k in range(rows + 1)], dtype=np.int64)


def slot_probs(rows: int, p_right: float = 0.5) -> np.ndarray:
    """Binomial probability of landing in slot k (k = number of right bounces)."""
    if not 0.0 <= p_right <= 1.0:
        raise ValueError("p_right must be between 0 and 1")
    k = np.arange(rows + 1)
    return paths(rows) * p_right**k * (1.0 - p_right) ** (rows - k)


def strip(rows: int, risk: str) -> np.ndarray:
    """Symmetric teaching multipliers, scaled so a fair board returns 0.99 per unit.

    These are example payouts for studying variance, not any game's paytable.
    Each multiplier is rounded to 4 decimals after scaling.
    """
    check_rows(rows)
    if risk not in RISKS:
        raise ValueError(f"risk must be one of {RISKS}, got {risk!r}")
    t = np.abs(np.arange(rows + 1) - rows / 2) / (rows / 2)
    if risk == "low":
        raw = 0.85 + 1.4 * t**1.6
    elif risk == "medium":
        raw = 0.35 + 8 * t**2.4
    else:
        raw = 0.12 + 40 * t**3.2
    mean = float(np.dot(slot_probs(rows), raw))
    return np.round(raw * TARGET_RETURN / mean, 4)


def strip_stats(mult: np.ndarray, probs: np.ndarray) -> tuple[float, float]:
    """Expected return and standard deviation of one 1-unit drop."""
    ev = float(np.dot(probs, mult))
    sd = math.sqrt(float(np.dot(probs, (mult - ev) ** 2)))
    return ev, sd


def drops_to_see_edge(sd: float, ev: float, z: float = 2.0) -> int:
    """Drops needed before z standard errors of the mean return fit inside the edge."""
    edge = 1.0 - ev
    if edge <= 0:
        raise ValueError("strip has no house edge")
    return math.ceil((z * sd / edge) ** 2)
