"""
Experiment: which identity-violating synthetic rows each method flags.

Supermarket Sales and Online Purchases obey exact arithmetic identities
(``_baselines.rules.RULE_SETS``; every real row satisfies them to 1e-3
relative error).  On the synthetic cohorts of each generator (no planted
corruption), a row "violates" when any identity fails; this is ground truth
that does not depend on any detector.

Per seed the real rows are split into model rows (80%) and calibration rows
(20%); HIF and every baseline (``_baselines.comparators``) are fitted on the
model rows and calibrated on the same calibration rows to the same
false-rejection rate, then audit whole synthetic rows.  Reported per method:

* recall on violating rows (how many of them it flags) and flag rate on
  satisfying rows;
* precision (share of its flags that violate an identity);
* ROC-AUC of its score for violation, and Spearman correlation of its score
  with the size of the violation (largest relative error);
* for HIF, the layer behind each flagged violating row.

The rule-check baseline of Long et al. checks these identities directly, so it
flags every violating row by construction: the reference a simple arithmetic
check gives.

Run:
    python scripts/09_arithmetic_identity_verification.py
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.metrics import roc_auc_score

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))

# ruff: noqa: E402
from _baselines.rules import RELATIVE_TOLERANCE, RULE_SETS
from _detection import Methods
from _exp_utils import IDENTITY_DATASETS, N_SEEDS, benchmark_cohort, generate

GENERATORS = ["gaussian", "vine", "ctgan", "tvae", "tabddpm"]
CALIBRATION_FRACTION = 0.2


def identity_error(dataset: str, rows: pd.DataFrame) -> np.ndarray:
    """Largest relative error over the dataset's identities, per row."""
    identities = RULE_SETS[dataset].identities
    if not identities:
        raise ValueError(f"{dataset} has no arithmetic identities")
    return np.max([i.relative_error(rows) for i in identities], axis=0)


def split_model_calibration(
    real: pd.DataFrame, seed: int
) -> tuple[pd.DataFrame, pd.DataFrame]:
    order = np.random.default_rng([seed, 1]).permutation(len(real))
    n_cal = int(round(CALIBRATION_FRACTION * len(real)))
    return (
        real.iloc[order[n_cal:]].reset_index(drop=True),
        real.iloc[order[:n_cal]].reset_index(drop=True),
    )


def method_metrics(violating: np.ndarray, error: np.ndarray, out: dict) -> dict:
    flags, scores = np.asarray(out["flags"], dtype=bool), np.asarray(out["scores"])
    both = violating.any() and (~violating).any()
    rho = spearmanr(scores, error).statistic if np.ptp(scores) > 0 else np.nan
    return {
        "flag_rate": float(flags.mean()),
        "recall_violating": float(flags[violating].mean())
        if violating.any()
        else np.nan,
        "flag_rate_satisfying": float(flags[~violating].mean())
        if (~violating).any()
        else np.nan,
        "precision": float(violating[flags].mean()) if flags.any() else np.nan,
        "roc_auc": float(roc_auc_score(violating, scores)) if both else np.nan,
        "spearman_severity": float(rho) if np.isfinite(rho) else np.nan,
    }


def run_seed(dataset: str, generator: str, seed: int, n_rows: int) -> list[dict]:
    real, _, n_synthetic = benchmark_cohort(dataset, n_rows, seed)
    synthetic = generate(real, n_synthetic, seed, generator)
    synthetic = synthetic[real.columns].reset_index(drop=True)
    error = identity_error(dataset, synthetic)
    violating = error > RELATIVE_TOLERANCE

    model, cal = split_model_calibration(real, seed)
    outputs = Methods(dataset, model, cal, seed).run(synthetic)
    rows = []
    for name, out in outputs.items():
        row = {
            "dataset": dataset,
            "generator": generator,
            "seed": seed,
            "method": name,
            "n_rows": len(synthetic),
            "violation_rate": float(violating.mean()),
            **method_metrics(violating, error, out),
        }
        if name == "HIF":
            caught = np.asarray(out["flags"], dtype=bool) & violating
            layers = pd.Series(out["layer"][caught]).value_counts()
            row.update({f"hif_caught_{k}": int(v) for k, v in layers.items()})
        rows.append(row)
    return rows


def summarize(raw: pd.DataFrame) -> pd.DataFrame:
    metrics = [
        "violation_rate",
        "flag_rate",
        "recall_violating",
        "flag_rate_satisfying",
        "precision",
        "roc_auc",
        "spearman_severity",
    ]
    grouped = raw.groupby(["dataset", "generator", "method"], sort=False)[metrics]
    return (
        pd.concat(
            [grouped.mean().add_suffix("_mean"), grouped.sem().add_suffix("_sem")],
            axis=1,
        )
        .round(4)
        .reset_index()
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[1])
    parser.add_argument("--seeds", type=int, default=N_SEEDS)
    parser.add_argument("--rows", type=int, default=2000)
    parser.add_argument("--generators", nargs="+", default=GENERATORS)
    parser.add_argument("--datasets", nargs="+", default=list(IDENTITY_DATASETS))
    parser.add_argument("--output-dir", default="outputs")
    args = parser.parse_args()

    rows = []
    for dataset in args.datasets:
        for generator in args.generators:
            for seed in range(42, 42 + args.seeds):
                rows += run_seed(dataset, generator, seed, args.rows)
                print(f"  {dataset}/{generator} seed {seed} done", flush=True)
    raw = pd.DataFrame(rows)
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    raw.to_csv(out_dir / "identity_verification_raw.csv", index=False)
    summary = summarize(raw)
    summary.to_csv(out_dir / "identity_verification_summary.csv", index=False)
    print(
        summary[
            [
                "dataset",
                "generator",
                "method",
                "violation_rate_mean",
                "recall_violating_mean",
                "flag_rate_satisfying_mean",
                "roc_auc_mean",
            ]
        ].to_string(index=False)
    )


if __name__ == "__main__":
    main()
