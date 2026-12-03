"""
Experiment: Stock SDV Gaussian Copula Audit on Constrained Domains (Q1).

Q: How does a stock, deployed synthesizer (SDV GaussianCopulaSynthesizer,
which models categorical-numeric dependence via Gaussianization) behave on
the arithmetic-constraint domains, relative to the repo's custom arms?

For each seed: fit SDV's synthesizer, seeded with the seed, on the real rows
of the Table 1 cell (``benchmark_cohort``: every row of these small tables)
and sample as many rows, then

(a) compute the Table 1 metric suite and the HIF audit (``audit_hif``, fitted
    on the real rows, as in script 03), and
(b) check the synthetic rows against the dataset's arithmetic identities, the
    ones script 09 uses (``_baselines.rules.RULE_SETS``, relative tolerance
    1e-3): the share of violating rows, the share of them among HIF-flagged
    and unflagged rows, and the Spearman correlation of HIF's anomaly score
    (1 - row validity) with the size of the violation.

Run:
    python scripts/17_stock_sdv_audit.py
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))

# ruff: noqa: E402
from _baselines.rules import RELATIVE_TOLERANCE, identity_error
from _exp_utils import (
    IDENTITY_DATASETS,
    N_SEEDS,
    aggregate_metrics,
    audit_hif,
    benchmark_cohort,
    seed_summary,
)

N_ROWS = 2000  # as in script 03; these tables have fewer rows, so all are used
METRICS = [
    "ks_complement",
    "alpha_precision",
    "beta_recall",
    "hif_score",
    "violation_rate",
    "flag_rate",
    "base_violation_rate",
    "confirmation_rate_flagged",
    "confirmation_rate_unflagged",
    "spearman_score_severity",
]


def generate_sdv_gaussian(real: pd.DataFrame, n: int, seed: int) -> pd.DataFrame:
    """SDV's stock GaussianCopulaSynthesizer, fitted and sampled under ``seed``
    (the generators' wrapper ``BaseGenerator._sdv_generate`` does the same)."""
    from sdv.metadata import Metadata
    from sdv.single_table import GaussianCopulaSynthesizer

    from tabular_polygraph._utils import set_seed

    set_seed(seed)
    meta = Metadata.detect_from_dataframe(data=real, table_name="t")
    synth = GaussianCopulaSynthesizer(meta)
    synth.fit(real)
    # SDV samples from its own fixed random state, not the global one.
    synth._set_random_state(seed)
    syn = synth.sample(n)
    return syn[real.columns].reset_index(drop=True)


def identity_audit(dataset: str, syn: pd.DataFrame, hif: dict) -> dict:
    """Identity violations of ``syn`` and how HIF's flags and scores track them."""
    error = identity_error(dataset, syn)
    violating = error > RELATIVE_TOLERANCE
    flagged = np.asarray(hif["row_flags"], dtype=bool)
    score = 1.0 - np.asarray(hif["row_validity"], dtype=float)
    rho = spearmanr(score, error).statistic if np.ptp(score) > 0 else np.nan
    return {
        "flag_rate": float(flagged.mean()),
        "base_violation_rate": float(violating.mean()),
        "confirmation_rate_flagged": float(violating[flagged].mean())
        if flagged.any()
        else np.nan,
        "confirmation_rate_unflagged": float(violating[~flagged].mean())
        if (~flagged).any()
        else np.nan,
        "spearman_score_severity": float(rho) if np.isfinite(rho) else np.nan,
    }


def run_seed(dataset: str, seed: int) -> dict:
    real, _, n = benchmark_cohort(dataset, N_ROWS, seed)
    syn = generate_sdv_gaussian(real, n, seed)
    agg = aggregate_metrics(real, syn, seed)
    hif = audit_hif(real, syn, seed=seed)
    return {
        "dataset": dataset,
        "generator": "sdv_gaussian_copula",
        "seed": seed,
        "n_real": len(real),
        "ks_complement": agg["ks_complement"],
        "alpha_precision": agg["alpha_precision"],
        "beta_recall": agg["beta_recall"],
        "hif_score": hif["hif_score"],
        "violation_rate": hif["violation_rate"],
        "lse_violation_rate": hif.get("lse_violation_rate", np.nan),
        "nic_violation_rate": hif.get("nic_violation_rate", np.nan),
        "rule_violation_rate": hif.get("rule_violation_rate", np.nan),
        **identity_audit(dataset, syn, hif),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[1])
    parser.add_argument("--seeds", type=int, default=N_SEEDS)
    parser.add_argument("--datasets", nargs="+", default=list(IDENTITY_DATASETS))
    parser.add_argument("--output-dir", default="outputs")
    args = parser.parse_args()

    rows = []
    for dataset in args.datasets:
        for seed in range(42, 42 + args.seeds):
            rows.append(run_seed(dataset, seed))
            print(f"  {dataset} seed {seed} done", flush=True)

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    raw = pd.DataFrame(rows)
    raw.to_csv(out_dir / "stock_sdv_audit_raw.csv", index=False)
    summary = seed_summary(raw, ["dataset", "generator"], METRICS)
    summary.to_csv(out_dir / "stock_sdv_audit_summary.csv", index=False)
    with pd.option_context("display.width", 200):
        print(summary.to_string(index=False))


if __name__ == "__main__":
    main()
