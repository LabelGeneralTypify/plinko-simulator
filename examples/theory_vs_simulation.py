"""Print the two tables used in the README: python examples/theory_vs_simulation.py"""

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from plinko_sim import chi_square, simulate, slot_probs, strip, strip_stats  # noqa: E402
from plinko_sim.model import RISKS, drops_to_see_edge  # noqa: E402

SEED = 2026

print("Table 1. 16 rows, fair board, seed 2026: distance from theory as drops grow")
print(f"{'drops':>11} {'max |share - p|':>16} {'total variation':>16} {'chi2':>8} {'df':>3} {'p':>7}")
probs = slot_probs(16)
for drops in (1_000, 10_000, 100_000, 1_000_000, 10_000_000):
    counts, _ = simulate(16, drops, seed=SEED)
    share = counts / drops
    stat, dof, p = chi_square(counts, probs)
    print(f"{drops:>11,} {np.abs(share - probs).max():>16.6f} "
          f"{0.5 * np.abs(share - probs).sum():>16.6f} {stat:>8.2f} {dof:>3} {p:>7.4f}")

print()
print("Table 2. Teaching strips, 1,000,000 drops each, seed 2026")
print(f"{'rows':>4} {'risk':>6} {'top x':>8} {'theory':>8} {'sd':>7} {'drops for 2 SE < edge':>22} {'simulated':>10}")
for rows in (8, 12, 16):
    for risk in RISKS:
        mult = strip(rows, risk)
        ev, sd = strip_stats(mult, slot_probs(rows))
        counts, _ = simulate(rows, 1_000_000, seed=SEED)
        sim = float(np.dot(counts, mult)) / 1_000_000
        print(f"{rows:>4} {risk:>6} {mult.max():>8.2f} {ev:>8.4f} {sd:>7.4f} "
              f"{drops_to_see_edge(sd, ev):>22,} {sim:>10.4f}")
