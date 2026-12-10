"""Plinko simulator: Monte Carlo drops checked against the binomial model."""

from .model import paths, slot_probs, strip, strip_stats
from .simulate import drop_chunk, simulate
from .stats import chi_square

__all__ = ["paths", "slot_probs", "strip", "strip_stats", "drop_chunk", "simulate", "chi_square"]
__version__ = "1.0.0"
