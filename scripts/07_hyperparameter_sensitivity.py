"""
Experiment: sensitivity of HIF to its hyperparameters.

HIF's defaults (5 hubs, 5th-percentile confidence floor, target false-
rejection rate 0.05) are fixed a priori and used unchanged on every benchmark;
this script only characterises how results move around them.  It is not used
to choose them.

For each seed the real sample is split in half.  HIF is fitted on one half;
the other half (genuine rows HIF never saw) has every categorical value of 5%
of its rows re-drawn from the real value pools.  On Census ACS the only
categorical column is ``state`` (the others are area-level rates), so the
corruption is deliberately subtle and the run characterises score stability;
on Adult (eight categorical columns) it is detectable, so recall can move.
For each setting we report:

* recall: share of the corrupted rows that are flagged;
* false-rejection rate (FRR): share of the clean held-out rows flagged, which
  should track ``target_frr``;
* the HIF pass rate of the whole evaluated cohort.

Sweeps (one at a time, others at their defaults):
  1. hub count K: {1, 3, 5, 10, 15}
  2. confidence-floor percentile: {1, 3, 5, 10}
  3. target false-rejection rate: {0.01, 0.05, 0.10, 0.20}

Writes ``hyperparameter_sensitivity_<dataset>_raw.csv`` and
``hyperparameter_sensitivity_<dataset>.csv`` (mean over seeds, standard error,
95% interval).

Run:
    python scripts/07_hyperparameter_sensitivity.py --dataset census_acs
    python scripts/07_hyperparameter_sensitivity.py --dataset adult
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))

# ruff: noqa: E402
from _corruptions import changed_cells
from _exp_utils import N_SEEDS, audit_hif, full_cohort, seed_summary

DEFAULTS = {"hif_hubs": 5, "confidence_percentile": 5.0, "target_frr": 0.05}
SWEEPS = {
    "hif_hubs": [1, 3, 5, 10, 15],
    "confidence_percentile": [1.0, 3.0, 5.0, 10.0],
    "target_frr": [0.01, 0.05, 0.10, 0.20],
}
CORRUPT_SHARE = 0.05


def split_and_corrupt(
    real: pd.DataFrame, seed: int
) -> tuple[pd.DataFrame, pd.DataFrame, np.ndarray]:
    """(fit half, evaluated half with 5% of rows re-drawn, corrupted mask).

    A row counts as corrupted only if a value actually changed: a re-drawn
    row can draw its own values back.
    """
    rng = np.random.default_rng([seed, 7])
    order = rng.permutation(len(real))
    half = len(real) // 2
    fit = real.iloc[order[:half]].reset_index(drop=True)
    original = real.iloc[order[half:]].reset_index(drop=True)
    evaluated = original.copy()
    rows = rng.choice(
        len(evaluated), size=int(round(CORRUPT_SHARE * len(evaluated))), replace=False
    )
    for col in evaluated.columns:
        if not pd.api.types.is_numeric_dtype(evaluated[col]):
            pool = fit[col].dropna().unique()
            evaluated.loc[rows, col] = rng.choice(pool, size=len(rows))
    corrupted = changed_cells(original, evaluated).any(axis=1).to_numpy()
    return fit, evaluated, corrupted


def evaluate(
    fit: pd.DataFrame,
    evaluated: pd.DataFrame,
    corrupted: np.ndarray,
    seed: int,
    **params,
) -> dict:
    res = audit_hif(fit, evaluated, seed=seed, **params)
    flags = np.asarray(res["row_flags"], dtype=bool)
    return {
        "recall": float(flags[corrupted].mean()),
        "false_rejection_rate": float(flags[~corrupted].mean()),
        "hif_score": res["hif_score"],
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="HIF hyperparameter sensitivity")
    parser.add_argument("--dataset", type=str, default="census_acs")
    parser.add_argument("--records", type=int, default=2000)
    parser.add_argument("--seeds", type=int, default=N_SEEDS)
    parser.add_argument("--output-dir", default="outputs")
    args = parser.parse_args()

    seeds = [42 + i for i in range(args.seeds)]
    cohorts = {
        s: split_and_corrupt(full_cohort(args.dataset, args.records, s), s)
        for s in seeds
    }

    rows = []
    for param, values in SWEEPS.items():
        print(f"\n[{param}]")
        for value in values:
            params = {**DEFAULTS, param: value}
            per_seed = [
                {"sweep": param, "value": value, "seed": s}
                | evaluate(*cohorts[s], s, **params)
                for s in seeds
            ]
            rows += per_seed
            mean = pd.DataFrame(per_seed).mean(numeric_only=True)
            print(
                f"  {param}={value}: recall={mean['recall']:.3f} "
                f"FRR={mean['false_rejection_rate']:.3f} "
                f"pass={mean['hif_score']:.3f}",
                flush=True,
            )

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    raw = pd.DataFrame(rows)
    stem = f"hyperparameter_sensitivity_{args.dataset}"
    raw.to_csv(out_dir / f"{stem}_raw.csv", index=False)
    out_path = out_dir / f"{stem}.csv"
    seed_summary(
        raw, ["sweep", "value"], ["recall", "false_rejection_rate", "hif_score"]
    ).to_csv(out_path, index=False)
    print(f"\nResults saved to {out_path}")


if __name__ == "__main__":
    main()
