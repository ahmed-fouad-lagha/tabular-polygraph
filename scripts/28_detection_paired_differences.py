"""
Analysis: paired per-seed differences in detection between HIF and each
learned baseline.

Reads ``outputs/detection_<dataset>_raw.csv`` (script 05; every method is
fitted, calibrated and evaluated on the same rows of each seed) and, for each
dataset, error type, corruption level and baseline, reports the mean over
seeds of HIF minus the baseline in ROC-AUC and in recall at the calibrated
cut-off, with a paired 95% t-interval.  Positive values favour HIF.

Writes ``outputs/detection_paired_differences.csv``.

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
METRICS = ["roc_auc", "recall"]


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
    rows = []
    for (error, level), g in raw.groupby(["corruption", "level"], sort=False):
        if error not in ERRORS:
            continue
        wide = {
            m: g.pivot_table(index="seed", columns="method", values=m) for m in METRICS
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


def main() -> None:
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
