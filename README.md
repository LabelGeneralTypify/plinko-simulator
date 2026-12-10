# Plinko Simulator

This Plinko simulator drops millions of balls through a board of 8 to 16 rows in Python and NumPy, pays each one from a low, medium or high multiplier strip and checks the slot counts against the binomial distribution.
One command runs a million drops in well under a second and writes a slot-frequency CSV, an optional per-drop CSV and a chart of simulation against theory.

![Plinko simulator: Monte Carlo ball drops on a peg board and the binomial bell curve](assets/banner.webp)

18+. The strips here are teaching examples that return 0.99 per unit bet, so every setting loses in the long run. If gambling stops being fun, take a break and get support.

Updated 10 December 2026.

## Model: binomial path

On a fair board the ball goes left or right with equal chance at each of `n` rows, and the slot it lands in is the number of right bounces `k`. The number of paths into slot `k` is `C(n, k)` out of `2^n`, so the slot follows a binomial distribution with `p = 0.5`.

8 rows give 256 paths:

| Slot k | 0 / 8 | 1 / 7 | 2 / 6 | 3 / 5 | 4 (centre) |
|---|---|---|---|---|---|
| Paths C(8, k) | 1 | 8 | 28 | 56 | 70 |
| Probability | 0.390625% | 3.125% | 10.9375% | 21.875% | 27.34375% |

The odds of each slot depend only on the number of rows. Risk changes the payouts. `plinko_sim/model.py` builds each strip from a fixed curve (flatter for low risk, steeper for high), then scales it so the expected return on a fair board is 0.99 and rounds to 4 decimals. The 8-row strips:

| Risk | Edge slots | Centre slot |
|---|---|---|
| low | 2.0552x | 0.7764x |
| medium | 7.3783x | 0.3093x |
| high | 15.3496x | 0.0459x |

These are the same strips the [browser Plinko simulator with charts and a chi-squared panel](https://labelgeneraltypify.github.io/provably-fair-guide/plinko-simulator/?utm_source=github&utm_medium=readme&utm_campaign=LabelGeneralTypify) uses. They are not any game's paytable. Real games print their own multipliers.

The code can drop a ball in three ways, and all three give the same distribution:

| Method | How one ball falls | Boards |
|---|---|---|
| `bits` (default) | One random integer in `[0, 2^n)`. Each bit is one row, 1 means right. The slot is the bit count. | fair only |
| `rows` | One uniform float per row, right when it is below `p_right`. | fair or tilted |
| `binomial` | NumPy's [`Generator.binomial`](https://numpy.org/doc/stable/reference/random/generated/numpy.random.Generator.binomial.html) draws the number of right bounces in one call. | fair or tilted |

The `bits` method works because every bit of an integer drawn uniformly from `[0, 2^n)` is an independent fair coin. It walks the actual path, just packed into one number.

## Run a simulation

Python 3.9 or newer with NumPy. Matplotlib is needed only for `--chart`.

```bash
git clone https://github.com/LabelGeneralTypify/plinko-simulator.git
cd plinko-simulator
pip install numpy matplotlib        # or: pip install .
python -m plinko_sim --chart
```

The defaults are 16 rows, high risk, 1,000,000 drops and seed 2026. The output:

```text
rows 16  risk high  drops 1,000,000  seed 2026  p_right 0.5  method bits
slot      mult    fair %     expected    landed       z
   0   41.7728    0.0015        15.26        15  -0.066
   1   27.2905    0.0244       244.14       250   0.375
   2   16.7127    0.1831      1831.05      1906   1.753
   3    9.3806    0.8545      8544.92      8474  -0.771
   4    4.6570    2.7771     27771.00     27699  -0.438
   5    1.9300    6.6650     66650.39     66026  -2.503
   6    0.6181   12.2192    122192.38    122179  -0.041
   7    0.1786   17.4561    174560.55    175138   1.521
   8    0.1249   19.6381    196380.62    196435   0.137
   9    0.1786   17.4561    174560.55    174468  -0.244
  10    0.6181   12.2192    122192.38    122096  -0.294
  11    1.9300    6.6650     66650.39     66877   0.909
  12    4.6570    2.7771     27771.00     27810   0.237
  13    9.3806    0.8545      8544.92      8454  -0.988
  14   16.7127    0.1831      1831.05      1891   1.402
  15   27.2905    0.0244       244.14       263   1.207
  16   41.7728    0.0015        15.26        19   0.958
return per unit  theory 0.989982  simulated 0.990642  (sd of one drop 1.9422)
chi-squared vs fair board  18.02 on 16 df, p = 0.3228
time 0.02 s  (50.5 M drops/s)
wrote out/plinko_16rows_high_1000000_seed2026_slots.csv, out/plinko_16rows_high_1000000_seed2026.png
```

The time line depends on your machine. Everything else repeats exactly for the same seed and settings.

| Option | Default | What it does |
|---|---|---|
| `--rows` | 16 | Peg rows, 8 to 16 |
| `--risk` | high | `low`, `medium` or `high` strip |
| `--drops` | 1000000 | Balls to drop |
| `--seed` | 2026 | Seed for NumPy's PCG64 generator |
| `--p-right` | 0.5 | Chance of a right bounce. Anything else is a tilted board |
| `--method` | bits | `bits`, `rows` or `binomial`. A tilted board switches to `binomial` |
| `--chunk` | 1000000 | Balls per batch, caps memory |
| `--out` | out | Output folder |
| `--drops-csv` | off | Also write every drop |
| `--chart` | off | Also write a PNG |

A board that leans right by two points:

```bash
python -m plinko_sim --rows 16 --drops 100000 --p-right 0.52 --method binomial
```

The chi-squared line compares any run with a fair 50/50 board, so a tilt like this one shows up as a p-value close to zero.

From Python:

```python
from plinko_sim import simulate, slot_probs, chi_square

counts, _ = simulate(rows=12, drops=500_000, seed=42)
stat, dof, p = chi_square(counts, slot_probs(12))
```

## Output CSV format

`<stem>_slots.csv` has one row per slot. The stem is `plinko_<rows>rows_<risk>_<drops>_seed<seed>`.

| Column | Meaning |
|---|---|
| `slot` | Number of right bounces, 0 to rows |
| `multiplier` | Payout of the chosen strip for this slot |
| `paths` | `C(rows, slot)` |
| `fair_probability` | `paths / 2^rows` |
| `expected_count` | `fair_probability * drops` |
| `observed_count` | Balls that landed here |
| `observed_share` | `observed_count / drops` |
| `z_score` | `(observed - expected) / sqrt(drops * p * (1 - p))` |

The first rows of the default run, saved in [`examples/plinko_16rows_high_1000000_seed2026_slots.csv`](examples/plinko_16rows_high_1000000_seed2026_slots.csv):

```csv
slot,multiplier,paths,fair_probability,expected_count,observed_count,observed_share,z_score
0,41.7728,1,0.0000152588,15.26,15,0.0000150000,-0.066
1,27.2905,16,0.0002441406,244.14,250,0.0002500000,0.375
2,16.7127,120,0.0018310547,1831.05,1906,0.0019060000,1.753
```

`<stem>_drops.csv` (with `--drops-csv`) has `drop,slot,multiplier`, one line per ball. A million drops make a file of roughly 16 MB, so leave it off for big runs unless you need the sequence.

## Theory vs simulation

The chart from `--chart` puts the simulated share of each slot next to `C(n, k) / 2^n` and shows each slot's z-score underneath. Out of 17 slots, one landing outside ±2 (slot 5 here) is ordinary.

![Plinko simulator chart: simulated slot shares against binomial theory for 1,000,000 drops on 16 rows](assets/theory-vs-simulation.png)

The chi-squared test follows the [NIST/SEMATECH handbook](https://www.itl.nist.gov/div898/handbook/eda/section3/eda35f.htm). Edge slots expected to get fewer than 5 balls are merged into their neighbour before the test, so 1,000 drops on 16 rows are scored as 11 groups and 10 degrees of freedom. The p-value comes from the regularized incomplete gamma function in `plinko_sim/stats.py`, with no SciPy needed.

`python examples/theory_vs_simulation.py` prints how the gap closes on 16 rows with seed 2026:

| Drops | Largest slot gap (share) | Total variation distance | Chi-squared | df | p |
|---|---|---|---|---|---|
| 1,000 | 0.034808 | 0.046753 | 16.54 | 10 | 0.0851 |
| 10,000 | 0.006508 | 0.016188 | 16.72 | 12 | 0.1604 |
| 100,000 | 0.001358 | 0.002915 | 12.97 | 14 | 0.5289 |
| 1,000,000 | 0.000624 | 0.001061 | 18.02 | 16 | 0.3228 |
| 10,000,000 | 0.000157 | 0.000359 | 11.33 | 16 | 0.7885 |

In theory each tenfold increase in drops cuts the gap by √10, about 3.2, and a single seed wobbles around that. The p-value doesn't trend upwards, because on a fair board it is uniform between 0 and 1 at any sample size.

The slot shape settles quickly. The return per unit settles much more slowly, because on the 16-row high strip a single drop pays anywhere from 0.1249x to 41.7728x. The same script prints the return of a million drops on each strip (the medium rows are left out here):

| Rows | Risk | Top multiplier | Theory | SD of one drop | Simulated, 1M drops |
|---|---|---|---|---|---|
| 8 | low | 2.06 | 0.9900 | 0.2351 | 0.9901 |
| 8 | high | 15.35 | 0.9900 | 1.9701 | 0.9914 |
| 12 | low | 2.19 | 0.9900 | 0.1829 | 0.9898 |
| 12 | high | 27.82 | 0.9900 | 1.9886 | 0.9876 |
| 16 | low | 2.26 | 0.9900 | 0.1514 | 0.9899 |
| 16 | high | 41.77 | 0.9900 | 1.9422 | 0.9906 |

A million drops on the 8-row high strip returned 0.9914, more than the theory, and on the 12-row high strip they fell 0.0024 short of it. The script also prints how many drops it takes before two standard errors fit inside the 1% edge, about 900 on the 16-row low strip and about 150,000 on the 16-row high strip. For the long-run arithmetic of the game itself, read [how Plinko works and the math behind it](https://labelgeneraltypify.github.io/provably-fair-guide/plinko/?utm_source=github&utm_medium=readme&utm_campaign=LabelGeneralTypify).

## Performance notes

`python bench/benchmark.py` times each method on 10,000,000 drops, best of 3. On an Apple M4 with NumPy 2.5.5:

| Rows | Method | Seconds | Million drops per second |
|---|---|---|---|
| 8 | bits | 0.068 | 148.1 |
| 8 | rows | 0.627 | 15.9 |
| 8 | binomial | 0.455 | 22.0 |
| 16 | bits | 0.063 | 158.1 |
| 16 | rows | 1.144 | 8.7 |
| 16 | binomial | 0.794 | 12.6 |

- `bits` draws one 32-bit integer per ball and counts its bits with [`np.bitwise_count`](https://numpy.org/doc/stable/reference/generated/numpy.bitwise_count.html) (NumPy 2.0+, with a lookup-table fallback for older versions). Its speed barely changes with the number of rows.
- `rows` draws one float per peg, so its cost grows with the rows. It also allocates `chunk × rows` floats per batch, 128 MB for a million balls on 16 rows. Lower `--chunk` on a small machine.
- `binomial` is the general tool for tilted boards.
- Balls are simulated in batches of `--chunk` and only the slot counts are kept, so a billion drops need no more memory than a million. Only `--drops-csv` keeps every slot, at one byte per ball.
- The first run after starting Python is slower while NumPy warms up. Time a second run.

## Tests

```bash
pip install pytest
python -m pytest -q
```

47 tests check that the paths sum to `2^n`, that every strip on 8 to 16 rows returns 0.99 within 0.0001 and is symmetric, that all three methods pass the chi-squared test on 200,000 drops, that a seed repeats a run exactly, that a 0.52 tilt is caught, that the gamma function matches known chi-squared quantiles, and that the CSV columns and totals are right.

To recheck a single provably fair drop rather than a whole distribution, the [provably fair calculator](https://github.com/LabelGeneralTypify/provably-fair-calculator) recomputes HMAC-SHA256 results from the server seed, client seed and nonce.

## FAQ

### What is a Plinko simulator?

It is a program that drops virtual balls through rows of pegs and counts where they land. This one runs on your computer, has no betting or accounts, and compares every run with the exact binomial odds.

### How accurate is a Plinko simulation?

The gap between simulated and true slot shares shrinks with the square root of the number of drops. After 1,000,000 drops on 16 rows no slot was off by more than 0.0007, and after 10,000,000 by more than 0.0002. The return per unit needs far more drops on a high-risk strip than the slot shape does.

### Does risk level change where the ball lands?

No. On a fair board the slot odds depend only on the number of rows. Risk changes the multipliers, which makes the results swing more while every strip here still averages 0.99 per unit.

### Can a simulator find a Plinko strategy that wins?

No. Each drop is independent and every strip returns less than the stake on average. Changing rows, risk or bet size spreads the results differently and leaves the expected loss in place.

### Can I export Plinko simulator results to Excel?

Yes. The slot CSV and the per-drop CSV open in Excel, Google Sheets or pandas.

## License

MIT, see [LICENSE](LICENSE).
