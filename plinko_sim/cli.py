"""Command line: python -m plinko_sim --rows 16 --risk high --drops 1000000"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np

from . import export, model, stats
from .simulate import DEFAULT_CHUNK, METHODS, simulate


def parse(argv=None):
    p = argparse.ArgumentParser(prog="plinko_sim", description="Monte Carlo Plinko simulator")
    p.add_argument("--rows", type=int, default=16, help="peg rows, 8 to 16 (default 16)")
    p.add_argument("--risk", choices=model.RISKS, default="high", help="teaching multiplier strip")
    p.add_argument("--drops", type=int, default=1_000_000, help="balls to drop (default 1000000)")
    p.add_argument("--seed", type=int, default=2026, help="RNG seed, same seed gives the same run")
    p.add_argument("--p-right", type=float, default=0.5, help="chance of a right bounce (default 0.5)")
    p.add_argument("--method", choices=METHODS, default=None,
                   help="sampler: bits (fair board), rows or binomial; default bits, or binomial if tilted")
    p.add_argument("--chunk", type=int, default=DEFAULT_CHUNK, help="balls per batch, caps memory")
    p.add_argument("--out", type=Path, default=Path("out"), help="output folder (default ./out)")
    p.add_argument("--drops-csv", action="store_true", help="also write every drop (about 16 MB per million)")
    p.add_argument("--chart", action="store_true", help="also write a PNG chart (needs matplotlib)")
    return p.parse_args(argv)


def main(argv=None) -> int:
    a = parse(argv)
    method = a.method or ("bits" if a.p_right == 0.5 else "binomial")
    model.check_rows(a.rows)
    mult = model.strip(a.rows, a.risk)
    fair = model.slot_probs(a.rows)
    paths = model.paths(a.rows)

    t0 = time.perf_counter()
    counts, slots = simulate(a.rows, a.drops, a.seed, a.p_right, method, a.chunk, a.drops_csv)
    secs = time.perf_counter() - t0

    theory_ev, theory_sd = model.strip_stats(mult, fair)
    sim_return = float(np.dot(counts, mult)) / a.drops
    stat, dof, pval = stats.chi_square(counts, fair)

    a.out.mkdir(parents=True, exist_ok=True)
    stem = f"plinko_{a.rows}rows_{a.risk}_{a.drops}_seed{a.seed}"
    export.write_slots_csv(a.out / f"{stem}_slots.csv", counts, fair, mult, paths)
    files = [f"{stem}_slots.csv"]
    if a.drops_csv:
        export.write_drops_csv(a.out / f"{stem}_drops.csv", slots, mult)
        files.append(f"{stem}_drops.csv")
    if a.chart:
        title = f"{a.drops:,} drops, {a.rows} rows, p_right={a.p_right}, seed {a.seed}"
        export.plot(a.out / f"{stem}.png", counts, fair, title)
        files.append(f"{stem}.png")

    print(f"rows {a.rows}  risk {a.risk}  drops {a.drops:,}  seed {a.seed}  "
          f"p_right {a.p_right}  method {method}")
    print(f"{'slot':>4} {'mult':>9} {'fair %':>9} {'expected':>12} {'landed':>9} {'z':>7}")
    for r in export.slot_rows(counts, fair, mult, paths):
        print(f"{r['slot']:>4} {float(r['multiplier']):>9.4f} "
              f"{100 * float(r['fair_probability']):>9.4f} {float(r['expected_count']):>12.2f} "
              f"{r['observed_count']:>9} {r['z_score']:>7}")
    print(f"return per unit  theory {theory_ev:.6f}  simulated {sim_return:.6f}  "
          f"(sd of one drop {theory_sd:.4f})")
    print(f"chi-squared vs fair board  {stat:.2f} on {dof} df, p = {pval:.4f}")
    print(f"time {secs:.2f} s  ({a.drops / secs / 1e6:.1f} M drops/s)")
    print("wrote " + ", ".join(str(a.out / f) for f in files))
    return 0


if __name__ == "__main__":
    sys.exit(main())
