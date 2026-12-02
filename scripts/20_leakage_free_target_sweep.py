"""Leakage-free target sweep: is utility recovery tied to hub targets?

Per dataset and seed, one pre-generator train/test split, one generator fit
and one HIF audit are shared by all candidate targets, so the retained
synthetic cohort is fixed and only the downstream label changes.  Whether a
target is a hub is read from the fitted auditor (not a fixed list).
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))

# ruff: noqa: E402
from _exp_utils import (
    N_SEEDS_PAIRED,
    generate,
    utility_cohort,
    utility_metrics_on_holdout,
)
from tabular_polygraph._config import HIFConfig
from tabular_polygraph.fidelity.hif.auditor import HIFAuditor

# dataset -> (target used to stratify the train/test split, candidate targets)
SWEEPS: dict[str, tuple[str, list[str]]] = {
    "census_acs": (
        "household_income",
        [
            "household_income",
            "housing_cost",
            "poverty_status",
            "education",
            "tenure",
            "cost_burden_pct",
            "employment_status",
            "household_size",
            "age_group",
        ],
    ),
    "credit": (
        "default_payment",
        [
            "default_payment",
            "pay_0",
            "pay_2",
            "pay_3",
            "pay_4",
            "pay_5",
            "pay_6",
            "limit_bal",
            "age",
            "bill_amt1",
            "pay_amt1",
        ],
    ),
}
GENERATORS = ("ctgan", "vine")


def _summary(raw: pd.DataFrame) -> pd.DataFrame:
    records = []
    for (dataset, generator, target), group in raw.groupby(
        ["dataset", "generator", "target"], sort=False
    ):
        delta = group["f1_hif"] - group["f1_full"]
        valid = delta.dropna()
        ci_low, ci_high = (np.nan, np.nan)
        p_value = np.nan
        if len(valid) >= 2:
            ci_low, ci_high = stats.t.interval(
                0.95, len(valid) - 1, loc=valid.mean(), scale=stats.sem(valid)
            )
            p_value = stats.ttest_1samp(valid, 0.0).pvalue
        records.append(
            {
                "dataset": dataset,
                "generator": generator,
                "target": target,
                "target_is_hub": bool(group["target_is_hub"].iloc[0]),
                "n_valid_seeds": len(valid),
                "retention_mean_pct": group["retention_pct"].mean(),
                "delta_f1_mean": valid.mean(),
                "paired_ttest_p": p_value,
                "delta_f1_ci_low": ci_low,
                "delta_f1_ci_high": ci_high,
            }
        )
    return pd.DataFrame(records)


def _seed_rows(
    dataset: str, split_target: str, targets: list[str], generator: str, seed: int
) -> list[dict]:
    train, test, n_synthetic = utility_cohort(dataset, split_target, 2000, seed)
    synthetic = generate(train, n_synthetic, seed, generator)
    synthetic = synthetic[train.columns.intersection(synthetic.columns).tolist()]
    auditor = HIFAuditor(HIFConfig(random_state=seed)).fit(train)
    keep = ~np.asarray(auditor.score(synthetic)["row_flags"], dtype=bool)
    retained = synthetic.loc[keep].reset_index(drop=True)
    hubs = set(auditor.oracle.hubs if auditor.oracle else [])
    print(f"{dataset}/{generator} seed={seed} retention={keep.mean():.1%}", flush=True)
    rows = []
    for target in targets:
        full = utility_metrics_on_holdout(train, synthetic, test, target, seed)
        filtered = utility_metrics_on_holdout(train, retained, test, target, seed)
        rows.append(
            {
                "dataset": dataset,
                "generator": generator,
                "seed": seed,
                "target": target,
                "target_is_hub": target in hubs,
                "retention_pct": keep.mean() * 100,
                "f1_full": full["f1"],
                "f1_hif": filtered["f1"],
            }
        )
    return rows


def run(n_seeds: int, output_dir: Path) -> tuple[Path, Path]:
    output_dir.mkdir(parents=True, exist_ok=True)
    raw_path = output_dir / "leakage_free_target_sweep_raw.csv"
    summary_path = output_dir / "leakage_free_target_sweep_summary.csv"
    rows = pd.read_csv(raw_path).to_dict("records") if raw_path.exists() else []
    if rows and "dataset" not in rows[0]:
        raise ValueError(f"{raw_path} predates the multi-dataset sweep; move it away")
    completed = {(r["dataset"], r["generator"], int(r["seed"])) for r in rows}

    for dataset, (split_target, targets) in SWEEPS.items():
        for generator in GENERATORS:
            for seed in range(42, 42 + n_seeds):
                if (dataset, generator, seed) in completed:
                    print(f"{dataset}/{generator} seed={seed} done", flush=True)
                    continue
                rows.extend(_seed_rows(dataset, split_target, targets, generator, seed))
                pd.DataFrame(rows).to_csv(raw_path, index=False)

    raw = pd.DataFrame(rows)
    _summary(raw).to_csv(summary_path, index=False)
    return raw_path, summary_path


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seeds", type=int, default=N_SEEDS_PAIRED)
    parser.add_argument(
        "--output-dir", type=Path, default=PROJECT_ROOT / "outputs/leakage_free"
    )
    args = parser.parse_args()
    raw, summary = run(args.seeds, args.output_dir)
    print(f"Raw results: {raw}")
    print(f"Summary: {summary}")
