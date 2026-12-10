"""Chi-squared goodness of fit without SciPy."""

from __future__ import annotations

import math

import numpy as np


def merge_small(observed: np.ndarray, expected: np.ndarray, min_expected: float = 5.0):
    """Merge edge slots into their neighbour until each group expects at least min_expected."""
    obs, exp = list(map(float, observed)), list(map(float, expected))
    while len(exp) > 2 and exp[0] < min_expected:
        o, e = obs.pop(0), exp.pop(0)
        obs[0] += o
        exp[0] += e
    while len(exp) > 2 and exp[-1] < min_expected:
        o, e = obs.pop(), exp.pop()
        obs[-1] += o
        exp[-1] += e
    return np.array(obs), np.array(exp)


def _gamma_q(a: float, x: float) -> float:
    """Regularized upper incomplete gamma Q(a, x) (Numerical Recipes series / continued fraction)."""
    if x <= 0:
        return 1.0
    gln = math.lgamma(a)
    if x < a + 1:
        ap, s, d = a, 1.0 / a, 1.0 / a
        for _ in range(1000):
            ap += 1
            d *= x / ap
            s += d
            if abs(d) < abs(s) * 1e-15:
                break
        return 1.0 - s * math.exp(-x + a * math.log(x) - gln)
    b = x + 1 - a
    c = 1e300
    d = 1 / b
    h = d
    for i in range(1, 1000):
        an = -i * (i - a)
        b += 2
        d = an * d + b
        d = 1e-300 if abs(d) < 1e-300 else d
        c = b + an / c
        c = 1e-300 if abs(c) < 1e-300 else c
        d = 1 / d
        delta = d * c
        h *= delta
        if abs(delta - 1) < 1e-15:
            break
    return math.exp(-x + a * math.log(x) - gln) * h


def chi_square(observed: np.ndarray, probs: np.ndarray) -> tuple[float, int, float]:
    """Return (statistic, degrees of freedom, p-value) against the given slot probabilities."""
    n = float(np.sum(observed))
    obs, exp = merge_small(np.asarray(observed), np.asarray(probs) * n)
    stat = float(np.sum((obs - exp) ** 2 / exp))
    dof = len(exp) - 1
    return stat, dof, _gamma_q(dof / 2, stat / 2)
