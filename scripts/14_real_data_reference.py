"""
Experiment: Real-Data Reference Floor for the Cross-Architecture Audit.

Computes the HIF auditor's own operating characteristics on genuine held-out
real data, providing the reference row for Table 1 and the empirical
false-rejection (violation) rate of the framework.

Protocol (held-out), per seed (the seeds of script 03), with the real rows
of the Table 1 cell (``benchmark_cohort``):
    * adult / credit / census_acs: the auditor is fitted on the training
      split Table 1's HIF is fitted on (70% of 2,000 rows) and scores the
      untouched test split (30%).
    * online_purchases (664) and supermarket_sales (1,000): Table 1 fits on
      every row, so none is left unseen; the auditor is fitted on 80% of them
      and scores the other 20%.

A "replayed training" row (auditor fit and scored on the same data) is also
written to expose the framework-level overfitting signature: the auditor scores
its own training data higher than fresh held-out real data.

Writes ``real_data_reference_raw.csv`` (one row per dataset, split and seed)
and ``real_data_reference.csv`` (mean over seeds, standard error, 95%
interval).

Run:
    python scripts/14_real_data_reference.py
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))

# ruff: noqa: E402
from _exp_utils import (
    BENCHMARK_DATASETS,
    N_SEEDS_PAIRED,
    audit_hif,
    benchmark_cohort,
    seed_summary,
)

N_ROWS = 2000  # as in script 03
HOLDOUT_FRACTION = 0.2  # datasets without a test split in Table 1


def split(dataset: str, seed: int) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Training rows and held-out real rows (see the module docstring)."""
    train, test, _ = benchmark_cohort(dataset, N_ROWS, seed)
    if test is None:
        held_out = train.sample(frac=HOLDOUT_FRACTION, random_state=seed)
        train, test = train.drop(held_out.index), held_out
    return train.reset_index(drop=True), test.reset_index(drop=True)


def audit(train: pd.DataFrame, scored: pd.DataFrame, seed: int) -> dict:
    res = audit_hif(train, scored, seed=seed)
    return {
        "n_train": len(train),
        "n_scored": len(scored),
        "hif_score": float(res["hif_score"]),
        "violation_rate": float(res["violation_rate"]),
    }


def run_seed(dataset: str, seed: int) -> list[dict]:
    train, test = split(dataset, seed)
    return [
        {"dataset": dataset, "split": "held_out", "seed": seed}
        | audit(train, test, seed),
        {"dataset": dataset, "split": "replay_train", "seed": seed}
        | audit(train, train, seed),
    ]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[1])
    parser.add_argument("--datasets", nargs="+", default=list(BENCHMARK_DATASETS))
    parser.add_argument("--seeds", type=int, default=N_SEEDS_PAIRED)
    parser.add_argument("--output-dir", default="outputs")
    args = parser.parse_args()

    rows = []
    for dataset in args.datasets:
        for seed in range(42, 42 + args.seeds):
            rows += run_seed(dataset, seed)
        print(f"  {dataset} done", flush=True)

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    raw = pd.DataFrame(rows)
    raw.to_csv(out_dir / "real_data_reference_raw.csv", index=False)
    summary = seed_summary(
        raw,
        ["dataset", "split", "n_train", "n_scored"],  # fixed per dataset
        ["hif_score", "violation_rate"],
    )
    summary.to_csv(out_dir / "real_data_reference.csv", index=False)
    with pd.option_context("display.width", 200):
        print(summary.to_string(index=False))


if __name__ == "__main__":
    main()
