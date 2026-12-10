"""Time each sampler on the same board: python bench/benchmark.py [drops]"""

import sys
import time

import numpy as np

sys.path.insert(0, ".")
from plinko_sim.simulate import METHODS, simulate  # noqa: E402

drops = int(sys.argv[1]) if len(sys.argv) > 1 else 10_000_000
print(f"numpy {np.__version__}, {drops:,} drops, chunk 1,000,000, best of 3")
print(f"{'rows':>4} {'method':>9} {'seconds':>8} {'M drops/s':>10}")
for rows in (8, 16):
    for method in METHODS:
        best = float("inf")
        for rep in range(3):
            t0 = time.perf_counter()
            simulate(rows, drops, seed=rep, method=method)
            best = min(best, time.perf_counter() - t0)
        print(f"{rows:>4} {method:>9} {best:>8.3f} {drops / best / 1e6:>10.1f}")
