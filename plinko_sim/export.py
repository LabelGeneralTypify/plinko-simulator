"""CSV and chart output."""

from __future__ import annotations

import csv
from pathlib import Path

import numpy as np

SLOT_COLUMNS = ["slot", "multiplier", "paths", "fair_probability",
                "expected_count", "observed_count", "observed_share", "z_score"]
DROP_COLUMNS = ["drop", "slot", "multiplier"]


def slot_rows(counts, probs, mult, paths):
    n = int(np.sum(counts))
    for k, c in enumerate(counts):
        exp = probs[k] * n
        sd = (n * probs[k] * (1 - probs[k])) ** 0.5
        yield {
            "slot": k,
            "multiplier": f"{mult[k]:.4f}",
            "paths": int(paths[k]),
            "fair_probability": f"{probs[k]:.10f}",
            "expected_count": f"{exp:.2f}",
            "observed_count": int(c),
            "observed_share": f"{c / n:.10f}",
            "z_score": f"{(c - exp) / sd:.3f}" if sd > 0 else "",
        }


def write_slots_csv(path: Path, counts, probs, mult, paths) -> None:
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=SLOT_COLUMNS)
        w.writeheader()
        w.writerows(slot_rows(counts, probs, mult, paths))


def write_drops_csv(path: Path, slots: np.ndarray, mult: np.ndarray) -> None:
    table = np.column_stack([np.arange(1, len(slots) + 1), slots, mult[slots]])
    np.savetxt(path, table, delimiter=",", header=",".join(DROP_COLUMNS),
               comments="", fmt=["%d", "%d", "%.4f"])


def plot(path: Path, counts, probs, title: str) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    n = int(np.sum(counts))
    k = np.arange(len(counts))
    fig, (top, bottom) = plt.subplots(2, 1, figsize=(10, 6.4), sharex=True,
                                      gridspec_kw={"height_ratios": [3, 1]})
    top.bar(k, counts / n, color="#00b8cc", label="simulated share")
    top.plot(k, probs, "o-", color="#8B5CF6", label="binomial theory C(n,k)/2^n")
    top.set_ylabel("share of drops")
    top.set_title(title)
    top.legend(frameon=False)
    sd = np.sqrt(n * probs * (1 - probs))
    z = (counts - probs * n) / sd
    bottom.bar(k, z, color=np.where(np.abs(z) > 2, "#c0392b", "#7f8c8d"))
    bottom.axhline(2, ls=":", color="#555")
    bottom.axhline(-2, ls=":", color="#555")
    bottom.set_ylabel("z-score")
    bottom.set_xlabel("slot (number of right bounces)")
    bottom.set_xticks(k)
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)
