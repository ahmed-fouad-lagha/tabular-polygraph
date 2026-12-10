"""
Analysis: rank correlation between cohort-level fidelity and the HIF pass rate.

Reads ``outputs/full_benchmark.csv`` (script 03; one row per dataset,
generator and seed), averages each generator--dataset cell over seeds, and
reports the Spearman correlation between a cohort-level metric (KS
complement, pairwise association similarity, alpha-precision) and the HIF pass
rate:

* over all 25 cells, and without the vine copula (whose empirical margins and
  independently sampled categorical columns make it the extreme case);
* within each dataset (five cells; no interval).

The 95% interval is a percentile bootstrap over cells (10,000 resamples,
fixed seed); it treats cells as exchangeable, which cells sharing a dataset
or a generator only approximate.

Writes ``outputs/fidelity_integrity_correlation.csv``.

Run:
    python scripts/27_fidelity_integrity_correlation.py
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

PROJECT_ROOT = Path(__file__).resolve().parents[1]
BENCHMARK_CSV = PROJECT_ROOT / "outputs" / "full_benchmark.csv"
OUTPUT_CSV = PROJECT_ROOT / "outputs" / "fidelity_integrity_correlation.csv"
METRICS = ["ks_complement", "association_similarity", "alpha_precision"]
N_BOOTSTRAP = 10_000
MIN_CELLS_FOR_INTERVAL = 10


def rho(x: np.ndarray, y: np.ndarray) -> float:
    return float(spearmanr(x, y).statistic)


def bootstrap_interval(x: np.ndarray, y: np.ndarray, seed: int = 0) -> tuple:
    rng = np.random.default_rng(seed)
    draws = []
    for _ in range(N_BOOTSTRAP):
        i = rng.integers(0, len(x), len(x))
        if np.ptp(x[i]) > 0 and np.ptp(y[i]) > 0:
            draws.append(rho(x[i], y[i]))
    return tuple(np.percentile(draws, [2.5, 97.5]))


def main() -> None:
    raw = pd.read_csv(BENCHMARK_CSV)
    raw["pass_rate"] = 1.0 - raw["violation_rate"]
    cells = raw.groupby(["dataset", "generator"])[[*METRICS, "pass_rate"]].mean()
    cells = cells.reset_index()

    scopes = {
        "all": cells,
        "without vine copula": cells[cells["generator"] != "vine"],
        **{f"within {d}": g for d, g in cells.groupby("dataset")},
    }
    rows = []
    for scope, g in scopes.items():
        for metric in METRICS:
            x, y = g[metric].to_numpy(), g["pass_rate"].to_numpy()
            low, high = (
                bootstrap_interval(x, y)
                if len(g) >= MIN_CELLS_FOR_INTERVAL
                else (np.nan, np.nan)
            )
            rows.append(
                {
                    "scope": scope,
                    "metric": metric,
                    "n_cells": len(g),
                    "spearman_rho": round(rho(x, y), 3),
                    "ci_low": round(low, 3),
                    "ci_high": round(high, 3),
                }
            )
    out = pd.DataFrame(rows)
    out.to_csv(OUTPUT_CSV, index=False)
    print(out.to_string(index=False))


if __name__ == "__main__":
    main()
