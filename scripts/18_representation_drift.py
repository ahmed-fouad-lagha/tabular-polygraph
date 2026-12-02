"""
Experiment: does HIF filtering remove some demographic groups more than
others?

Per seed the leakage-free benchmark frames are used (``benchmark_cohort``):
the generator and HIF see only the real training rows; the held-out real test
rows are genuine records.  For each sensitive attribute and each of its
groups:

* share of the synthetic cohort before and after HIF filtering, and the mean
  absolute shift a random filter keeping as many rows produces
  (``RANDOM_DRAWS`` draws: the noise floor of a shift);
* flag rate of HIF on the group's synthetic rows;
* false-rejection rate of HIF on the group's genuine test rows: whether HIF
  rejects real members of a group more often (the fairness question).

The audited data are the dataset's own columns.  Age groups (Credit) are
quartiles of the training ages, used for reporting only and never added to the
data the generator or HIF see.  Gaps between groups are taken over groups
with at least ``MIN_GROUP`` rows; every group is reported.

Run:
    python scripts/18_representation_drift.py --generators ctgan tvae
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
from _detection import TARGET_FRR, hif_outputs
from _exp_utils import N_SEEDS, benchmark_cohort, generate, seed_summary
from tabular_polygraph.fidelity.hif.auditor import HIFAuditor
from tabular_polygraph.fidelity.hif.orchestrator import build_hif_config

ATTRIBUTES = {"adult": ["sex", "race"], "credit": ["sex", "marriage", "age"]}
BINNED = {"age"}  # numeric attributes reported by training quartiles
GENERATORS = ["gaussian", "vine", "ctgan", "tvae", "tabddpm"]
MIN_GROUP = 30
RANDOM_DRAWS = 20


def group_labels(frame: pd.DataFrame, attr: str, train: pd.DataFrame) -> pd.Series:
    """Group of each row; numeric attributes by quartiles of the training rows."""
    if attr not in BINNED:
        return frame[attr].astype(str).reset_index(drop=True)
    edges = np.unique(np.quantile(train[attr].astype(float), [0, 0.25, 0.5, 0.75, 1]))
    edges[0], edges[-1] = -np.inf, np.inf
    return pd.cut(frame[attr].astype(float), edges).astype(str).reset_index(drop=True)


def random_shift(groups: pd.Series, keep: int, seed: int) -> dict[str, float]:
    """Mean absolute share shift (percentage points) per group under a random
    filter keeping ``keep`` rows."""
    before = groups.value_counts(normalize=True)
    shifts = []
    for draw in range(RANDOM_DRAWS):
        rng = np.random.default_rng([seed, draw])
        kept = groups.iloc[rng.choice(len(groups), size=keep, replace=False)]
        after = kept.value_counts(normalize=True).reindex(before.index, fill_value=0.0)
        shifts.append((after - before).abs() * 100)
    return pd.concat(shifts, axis=1).mean(axis=1).to_dict()


def run_seed(dataset: str, generator: str, seed: int, n_rows: int) -> list[dict]:
    train, test, n_synthetic = benchmark_cohort(dataset, n_rows, seed)
    if test is None:
        raise ValueError(f"{dataset} has no held-out test rows (no utility target)")
    syn = generate(train, n_synthetic, seed, generator)
    syn = syn[train.columns].reset_index(drop=True)
    hif = HIFAuditor(build_hif_config(random_state=seed, target_frr=TARGET_FRR)).fit(
        train
    )
    syn_flags = hif_outputs(hif.score(syn))["flags"]
    test_flags = hif_outputs(hif.score(test))["flags"]
    retained = ~syn_flags

    rows = []
    for attr in ATTRIBUTES[dataset]:
        syn_groups = group_labels(syn, attr, train)
        test_groups = group_labels(test, attr, train)
        floor = random_shift(syn_groups, int(retained.sum()), seed)
        for group in sorted(set(syn_groups) | set(test_groups)):
            in_syn = (syn_groups == group).to_numpy()
            in_test = (test_groups == group).to_numpy()
            share_before = in_syn.mean()
            share_after = in_syn[retained].mean() if retained.any() else np.nan
            rows.append(
                {
                    "dataset": dataset,
                    "generator": generator,
                    "seed": seed,
                    "attribute": attr,
                    "group": group,
                    "retention": float(retained.mean()),
                    "n_synthetic": int(in_syn.sum()),
                    "share_before": float(share_before),
                    "share_after": float(share_after),
                    "shift_pp": float((share_after - share_before) * 100),
                    "random_shift_pp": float(floor.get(group, np.nan)),
                    "flag_rate_synthetic": float(syn_flags[in_syn].mean())
                    if in_syn.any()
                    else np.nan,
                    "n_test": int(in_test.sum()),
                    "frr_genuine": float(test_flags[in_test].mean())
                    if in_test.any()
                    else np.nan,
                }
            )
    return rows


def attribute_summary(raw: pd.DataFrame) -> pd.DataFrame:
    """Per attribute and seed: gaps over groups with at least MIN_GROUP rows,
    then their mean over seeds with standard error and 95% interval."""

    def gaps(g: pd.DataFrame) -> pd.Series:
        syn = g[g["n_synthetic"] >= MIN_GROUP]
        test = g[g["n_test"] >= MIN_GROUP]
        return pd.Series(
            {
                "retention": g["retention"].iloc[0],
                "max_abs_shift_pp": syn["shift_pp"].abs().max(),
                "max_random_shift_pp": syn["random_shift_pp"].max(),
                "flag_rate_gap_synthetic": syn["flag_rate_synthetic"].max()
                - syn["flag_rate_synthetic"].min(),
                "frr_gap_genuine": test["frr_genuine"].max()
                - test["frr_genuine"].min(),
                "groups_compared_genuine": len(test),
            }
        )

    keys = ["dataset", "generator", "attribute"]
    per_seed = (
        raw.groupby([*keys, "seed"], sort=False)
        .apply(gaps, include_groups=False)
        .reset_index()
    )
    metrics = [c for c in per_seed.columns if c not in (*keys, "seed")]
    return seed_summary(per_seed, keys, metrics)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[1])
    parser.add_argument("--seeds", type=int, default=N_SEEDS)
    parser.add_argument("--rows", type=int, default=2000)
    parser.add_argument("--generators", nargs="+", default=GENERATORS)
    parser.add_argument("--datasets", nargs="+", default=list(ATTRIBUTES))
    parser.add_argument("--output-dir", default="outputs")
    args = parser.parse_args()

    rows = []
    for dataset in args.datasets:
        for generator in args.generators:
            for seed in range(42, 42 + args.seeds):
                rows += run_seed(dataset, generator, seed, args.rows)
            print(f"  {dataset}/{generator} done", flush=True)
    raw = pd.DataFrame(rows)
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    raw.to_csv(out_dir / "representation_drift_raw.csv", index=False)
    group_keys = ["dataset", "generator", "attribute", "group"]
    group_metrics = [
        c for c in raw.select_dtypes("number").columns if c not in (*group_keys, "seed")
    ]
    groups = seed_summary(raw, group_keys, group_metrics)
    groups.to_csv(out_dir / "representation_drift_groups.csv", index=False)
    summary = attribute_summary(raw)
    summary.to_csv(out_dir / "representation_drift_summary.csv", index=False)
    with pd.option_context("display.width", 200):
        print(summary.to_string(index=False))


if __name__ == "__main__":
    main()
