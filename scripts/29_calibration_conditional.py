"""
Analysis: the false-rejection rate of a single audit, given its calibration
sample.

Proposition 1 bounds the false-rejection probability averaged over
calibration samples.  For one fixed calibration sample of size n, with
continuous scores and an exchangeable genuine record, the probability of
flagging that record is Beta(k, n + 1 - k) distributed over calibration
samples, k = floor(alpha (n + 1)) (Vovk 2012; Angelopoulos and Bates 2023):
its mean, k / (n + 1), is the attainable rate, below alpha; ties make it
smaller.  For each experiment with genuine held-out records, this script
reports n, k, k / (n + 1), the standard deviation and 95% range of that Beta
distribution, the 95% range it implies for the rate measured on m genuine
records (beta-binomial), and the measured false-rejection rate per seed with
the share of seeds inside that range.

Inputs: ``outputs/detection_<dataset>_genuine_frr.csv`` (script 05; the
calibration and evaluation sets have the same size) and
``outputs/real_data_reference_raw.csv`` (script 14; HIF holds out
``calibration_fraction`` of its training rows).

Writes ``outputs/calibration_conditional.csv``.

Run:
    python scripts/29_calibration_conditional.py
"""

from __future__ import annotations

import math
from pathlib import Path

import pandas as pd
from scipy import stats

PROJECT_ROOT = Path(__file__).resolve().parents[1]
OUTPUTS = PROJECT_ROOT / "outputs"
ALPHA = 0.05
CALIBRATION_FRACTION = 0.2  # HIF's default calibration_fraction (script 14)


def beta_summary(n: int, m: int, alpha: float = ALPHA) -> dict:
    """Distribution over calibration samples of the conditional
    false-rejection probability of the split-conformal threshold."""
    k = math.floor(alpha * (n + 1))
    if k < 1:
        return {"n_cal": n, "n_eval": m, "k": k, "attainable": 0.0}
    dist = stats.beta(k, n + 1 - k)
    # the measured rate on m genuine records adds binomial noise
    measured_rate = stats.betabinom(m, k, n + 1 - k)
    return {
        "n_cal": n,
        "n_eval": m,
        "k": k,
        "attainable": k / (n + 1),
        "beta_sd": float(dist.std()),
        "beta_q025": float(dist.ppf(0.025)),
        "beta_q975": float(dist.ppf(0.975)),
        "measured_q025": float(measured_rate.ppf(0.025)) / m,
        "measured_q975": float(measured_rate.ppf(0.975)) / m,
    }


def measured(frr: pd.Series, summary: dict) -> dict:
    tol = 5e-5  # the measured rates are stored rounded to four decimals
    inside = frr.between(
        summary.get("measured_q025", 0) - tol, summary.get("measured_q975", 1) + tol
    )
    return {
        "n_seeds": len(frr),
        "frr_mean": float(frr.mean()),
        "frr_min": float(frr.min()),
        "frr_max": float(frr.max()),
        "share_seeds_in_range": float(inside.mean()),
        "n_seeds_below_range": int((frr < summary.get("measured_q025", 0) - tol).sum()),
    }


def main() -> None:
    rows = []
    for dataset in ["census_acs", "online_purchases"]:
        path = OUTPUTS / f"detection_{dataset}_genuine_frr.csv"
        if not path.exists():
            continue
        g = pd.read_csv(path)
        g = g[g["method"] == "HIF"]
        n = int(g["n"].iloc[0])  # calibration and evaluation sets are equal
        summary = beta_summary(n, n)
        rows.append(
            {"experiment": "detection", "dataset": dataset}
            | summary
            | measured(g["frr"], summary)
        )
    ref = OUTPUTS / "real_data_reference_raw.csv"
    if ref.exists():
        r = pd.read_csv(ref)
        r = r[r["split"] == "held_out"]
        for dataset, g in r.groupby("dataset", sort=False):
            n_cal = max(int(round(CALIBRATION_FRACTION * g["n_train"].iloc[0])), 1)
            summary = beta_summary(n_cal, int(g["n_scored"].iloc[0]))
            rows.append(
                {"experiment": "generator audit reference", "dataset": dataset}
                | summary
                | measured(g["violation_rate"], summary)
            )
    out = pd.DataFrame(rows).round(4)
    out.to_csv(OUTPUTS / "calibration_conditional.csv", index=False)
    print(out.to_string(index=False))


if __name__ == "__main__":
    main()
