import csv
import math

import numpy as np
import pytest

from plinko_sim import chi_square, paths, simulate, slot_probs, strip, strip_stats
from plinko_sim.cli import main
from plinko_sim.model import RISKS, drops_to_see_edge
from plinko_sim.stats import _gamma_q, merge_small

ROWS = range(8, 17)


@pytest.mark.parametrize("rows", ROWS)
def test_paths_and_probs(rows):
    assert paths(rows).sum() == 2**rows
    assert slot_probs(rows).sum() == pytest.approx(1.0, abs=1e-12)
    assert slot_probs(rows, 0.53).sum() == pytest.approx(1.0, abs=1e-12)


def test_sixteen_row_numbers():
    assert paths(16)[8] == 12_870
    assert slot_probs(16)[8] == pytest.approx(0.196381, abs=1e-6)
    assert slot_probs(16)[0] == 1 / 65_536


@pytest.mark.parametrize("rows", ROWS)
@pytest.mark.parametrize("risk", RISKS)
def test_strips_return_099(rows, risk):
    mult = strip(rows, risk)
    assert np.array_equal(mult, mult[::-1])
    ev, _ = strip_stats(mult, slot_probs(rows))
    assert ev == pytest.approx(0.99, abs=1e-4)


def test_high_strip_sd_and_edge():
    ev, sd = strip_stats(strip(16, "high"), slot_probs(16))
    assert round(sd, 4) == 1.9422
    assert drops_to_see_edge(sd, ev) > 100_000


@pytest.mark.parametrize("method", ["bits", "rows", "binomial"])
def test_methods_fit_fair_board(method):
    counts, _ = simulate(16, 200_000, seed=7, method=method)
    assert counts.sum() == 200_000
    _, dof, p = chi_square(counts, slot_probs(16))
    assert dof == 14  # the two edge slots expect 3 balls each and are merged
    assert p > 0.001


def test_seed_repeats_and_chunks_do_not_matter_for_totals():
    a, _ = simulate(12, 50_000, seed=1)
    b, _ = simulate(12, 50_000, seed=1)
    c, _ = simulate(12, 50_000, seed=2)
    assert np.array_equal(a, b)
    assert not np.array_equal(a, c)
    d, kept = simulate(12, 50_000, seed=1, chunk=7_000, keep_slots=True)
    assert d.sum() == 50_000 and len(kept) == 50_000
    assert np.array_equal(np.bincount(kept, minlength=13), d)


def test_bits_refuses_tilt():
    with pytest.raises(ValueError):
        simulate(16, 10, p_right=0.51, method="bits")


def test_tilted_board_is_caught():
    counts, _ = simulate(16, 100_000, seed=3, p_right=0.52, method="binomial")
    _, _, p = chi_square(counts, slot_probs(16))
    assert p < 1e-6


def test_gamma_q_matches_known_values():
    assert _gamma_q(1.0, 3.0) == pytest.approx(math.exp(-3.0), rel=1e-12)
    # 95th percentile of chi-squared with 16 df is 26.296
    assert _gamma_q(8.0, 26.296 / 2) == pytest.approx(0.05, abs=1e-4)
    assert _gamma_q(8.0, 7.962 / 2) == pytest.approx(0.95, abs=1e-4)


def test_merge_small_keeps_totals():
    exp = slot_probs(16) * 1000
    obs, e = merge_small(np.round(exp), exp)
    assert len(e) == 11
    assert e.min() >= 5 and e.sum() == pytest.approx(1000)
    assert obs.sum() == np.round(exp).sum()


def test_cli_writes_csvs(tmp_path, capsys):
    main(["--rows", "10", "--risk", "medium", "--drops", "20000", "--seed", "5",
          "--out", str(tmp_path), "--drops-csv"])
    out = capsys.readouterr().out
    assert "chi-squared" in out
    slots = list(csv.DictReader(open(tmp_path / "plinko_10rows_medium_20000_seed5_slots.csv")))
    assert len(slots) == 11
    assert sum(int(r["observed_count"]) for r in slots) == 20_000
    assert sum(int(r["paths"]) for r in slots) == 1024
    with open(tmp_path / "plinko_10rows_medium_20000_seed5_drops.csv") as f:
        lines = f.read().splitlines()
    assert lines[0] == "drop,slot,multiplier"
    assert len(lines) == 20_001
