"""
Analysis: paired per-seed differences between HIF and each learned baseline,
on planted errors and on the identity-violating synthetic records.

Reads ``outputs/detection_<dataset>_raw.csv`` (script 05; every method is
fitted, calibrated and evaluated on the same rows of each seed) and, for each
dataset, error type, corruption level and baseline, reports the mean over
seeds of HIF minus the baseline in ROC-AUC and in recall at the calibrated
cut-off, with a paired 95% t-interval.  Positive values favour HIF.  For
conditional swaps it also compares attribution: the share of flagged swapped
records whose blamed column is a swapped one (``attribution_accuracy``) and
the share of all swapped records detected and attributed correctly
(``attributed_share``).

Reads ``outputs/identity_verification_raw.csv`` (script 09; every method
scores the same synthetic records of each seed) and reports, per dataset and
generator, HIF minus each baseline in recall on the identity-violating
records and in ROC-AUC, paired by seed; ROC-AUC uses only seeds with at least
ten records that satisfy the identities.

Writes ``outputs/detection_paired_differences.csv`` and
``outputs/identity_paired_differences.csv``.

Run:
    python scripts/28_detection_paired_differences.py
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

PROJECT_ROOT = Path(__file__).resolve().parents[1]
OUTPUTS = PROJECT_ROOT / "outputs"
DATASETS = ["census_acs", "online_purchases"]
ERRORS = ["marginal_resampling", "conditional_swap", "imputation_artifact"]
BASELINES = ["FRaC", "ALSO", "GMM"]
METRICS = ["roc_auc", "recall", "attribution_accuracy", "attributed_share"]
IDENTITY_METRICS = {"recall_violating": "recall", "roc_auc": "roc_auc"}


def paired(diff: np.ndarray) -> dict:
    """Mean of paired differences with its 95% t-interval."""
    diff = diff[np.isfinite(diff)]
    n = len(diff)
    mean = float(diff.mean()) if n else np.nan
    if n < 2:
        return {"n_seeds": n, "mean": mean, "ci_low": np.nan, "ci_high": np.nan}
    half = stats.sem(diff) * stats.t.ppf(0.975, n - 1)
    return {"n_seeds": n, "mean": mean, "ci_low": mean - half, "ci_high": mean + half}


def differences(raw: pd.DataFrame, dataset: str) -> list[dict]:
    raw = raw[(raw["cohort"] == "real") & (raw["kind"] == "error")]
    if {"attribution_accuracy", "n_attributed", "n_marked"} <= set(raw):
        raw = raw.assign(
            attributed_share=raw["attribution_accuracy"]
            * raw["n_attributed"]
            / raw["n_marked"]
        )
    rows = []
    for (error, level), g in raw.groupby(["corruption", "level"], sort=False):
        if error not in ERRORS:
            continue
        wide = {
            m: g.pivot_table(index="seed", columns="method", values=m)
            for m in METRICS
            if m in g
        }
        for baseline in BASELINES:
            for metric, table in wide.items():
                if "HIF" not in table or baseline not in table:
                    continue
                diff = (table["HIF"] - table[baseline]).to_numpy(dtype=float)
                rows.append(
                    {
                        "dataset": dataset,
                        "corruption": error,
                        "level": level,
                        "baseline": baseline,
                        "metric": metric,
                        **paired(diff),
                    }
                )
    return rows


MIN_SATISFYING = 10  # ROC-AUC needs ten identity-satisfying rows per seed


def identity_differences(raw: pd.DataFrame) -> list[dict]:
    n_satisfying = (raw["n_rows"] * (1 - raw["violation_rate"])).round()
    raw = raw.assign(roc_auc=raw["roc_auc"].mask(n_satisfying < MIN_SATISFYING))
    rows = []
    for (dataset, generator), g in raw.groupby(["dataset", "generator"], sort=False):
        for column, metric in IDENTITY_METRICS.items():
            table = g.pivot_table(index="seed", columns="method", values=column)
            for baseline in BASELINES:
                if "HIF" not in table or baseline not in table:
                    continue
                diff = (table["HIF"] - table[baseline]).to_numpy(dtype=float)
                rows.append(
                    {
                        "dataset": dataset,
                        "generator": generator,
                        "baseline": baseline,
                        "metric": metric,
                        **paired(diff),
                    }
                )
    return rows


def main() -> None:
    identity = OUTPUTS / "identity_verification_raw.csv"
    if identity.exists():
        out = pd.DataFrame(identity_differences(pd.read_csv(identity))).round(4)
        out.to_csv(OUTPUTS / "identity_paired_differences.csv", index=False)
        print(out.to_string(index=False))
    rows = []
    for dataset in DATASETS:
        path = OUTPUTS / f"detection_{dataset}_raw.csv"
        if path.exists():
            rows += differences(pd.read_csv(path), dataset)
    out = pd.DataFrame(rows).round(4)
    out.to_csv(OUTPUTS / "detection_paired_differences.csv", index=False)
    print(out.to_string(index=False))


if __name__ == "__main__":
    main()
