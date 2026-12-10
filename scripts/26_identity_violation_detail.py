"""
Experiment: per-row detail of HIF on identity-violating synthetic rows.

Re-scores the cohorts of ``09_arithmetic_identity_verification.py`` (same
generators, seeds, model/calibration split and HIF configuration; cohorts are
read from the synthetic-data cache when present) and writes one line per
synthetic row, so that questions the summary table cannot answer can be
studied:

* recall by violation size: the largest relative identity error of each row;
* attribution on real generator failures: whether the column HIF blames
  belongs to an identity the row violates;
* the same for the categorical pairings of ``RULE_SETS`` (Supermarket Sales:
  branch and city), whose valid combinations are those of the real rows;
* rows HIF flags although they satisfy every identity: their layer p-values,
  their distance to the nearest real model row (standardised numeric
  columns), to separate dependency checks from rarity, and whether they
  satisfy the identities only trivially (every identity's target is zero,
  e.g. a zero price, subtotal and total).

Writes ``identity_violation_detail_raw.csv.gz`` (one line per row) and
``identity_violation_detail_summary.csv`` (mean over seeds, per dataset and
generator: recall overall and by violation size, attribution accuracy, the
flag rate and distance to real rows of identity-satisfying rows and, for the
categorical pairing, recall, attribution and the ROC-AUC of HIF and of each
layer's p-value).  Rates on fewer than ten rows in a seed are left out.

Run:
    python scripts/26_identity_violation_detail.py
    python scripts/26_identity_violation_detail.py --from-raw  # summary only
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score
from sklearn.neighbors import NearestNeighbors

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))

# ruff: noqa: E402
from _baselines.rules import RELATIVE_TOLERANCE, RULE_SETS
from _detection import TARGET_FRR, hif_outputs
from _exp_utils import (
    IDENTITY_DATASETS,
    N_SEEDS,
    benchmark_cohort,
    generate,
    seed_summary,
)
from tabular_polygraph.fidelity.hif.auditor import HIFAuditor
from tabular_polygraph.fidelity.hif.orchestrator import build_hif_config

GENERATORS = ["gaussian", "vine", "ctgan", "tvae", "tabddpm"]
CALIBRATION_FRACTION = 0.2  # as in script 09
# Largest relative identity error: within tolerance, then decades above it.
SIZE_BINS = [0.0, RELATIVE_TOLERANCE, 1e-2, 1e-1, 1.0, np.inf]
SIZE_LABELS = ["satisfying", "1e-3 to 1e-2", "1e-2 to 0.1", "0.1 to 1", "above 1"]


def split_model_calibration(
    real: pd.DataFrame, seed: int
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """The split of script 09 (same permutation stream)."""
    order = np.random.default_rng([seed, 1]).permutation(len(real))
    n_cal = int(round(CALIBRATION_FRACTION * len(real)))
    return (
        real.iloc[order[n_cal:]].reset_index(drop=True),
        real.iloc[order[:n_cal]].reset_index(drop=True),
    )


def _tuples(rows: pd.DataFrame, group: tuple[str, ...]) -> pd.Series:
    return rows[list(group)].astype(str).agg("||".join, axis=1)


def nearest_real_distance(model: pd.DataFrame, rows: pd.DataFrame) -> np.ndarray:
    """Distance to the nearest real model row on standardised numeric columns."""
    num = model.select_dtypes("number").columns
    mu, sd = model[num].mean(), model[num].std(ddof=0).replace(0, 1)
    ref = ((model[num] - mu) / sd).to_numpy(dtype=float)
    query = ((rows[num] - mu) / sd).to_numpy(dtype=float)
    dist, _ = NearestNeighbors(n_neighbors=1).fit(ref).kneighbors(query)
    return dist[:, 0]


def run_seed(dataset: str, generator: str, seed: int, n_rows: int) -> pd.DataFrame:
    real, _, n_synthetic = benchmark_cohort(dataset, n_rows, seed)
    synthetic = generate(real, n_synthetic, seed, generator)
    synthetic = synthetic[real.columns].reset_index(drop=True)

    identities = RULE_SETS[dataset].identities
    errors = np.vstack([i.relative_error(synthetic) for i in identities])
    broken = ~(errors <= RELATIVE_TOLERANCE)  # NaN counts as broken
    max_error = np.nanmax(np.where(np.isfinite(errors), errors, np.inf), axis=0)

    groups = RULE_SETS[dataset].groups
    group_broken = [
        ~_tuples(synthetic, g).isin(set(_tuples(real, g))).to_numpy() for g in groups
    ]
    group_columns = [
        sorted({c for k, g in enumerate(groups) if group_broken[k][r] for c in g})
        for r in range(len(synthetic))
    ]

    model, cal = split_model_calibration(real, seed)
    auditor = HIFAuditor(
        build_hif_config(random_state=seed, target_frr=TARGET_FRR)
    ).fit(model, calibration_data=cal)
    result = auditor.score(synthetic)
    out = hif_outputs(result)

    violated_columns = [
        sorted({c for k, i in enumerate(identities) if broken[k, r] for c in i.columns})
        for r in range(len(synthetic))
    ]
    blamed = out["blamed"]
    frame = pd.DataFrame(
        {
            "dataset": dataset,
            "generator": generator,
            "seed": seed,
            "row": np.arange(len(synthetic)),
            "violating": broken.any(axis=0),
            "n_identities_broken": broken.sum(axis=0),
            "max_relative_error": max_error,
            "trivially_satisfying": ~broken.any(axis=0)
            & np.all([synthetic[i.target].to_numpy() == 0 for i in identities], axis=0),
            "violated_columns": ["|".join(c) for c in violated_columns],
            "flag": out["flags"],
            "score": out["scores"],
            "layer": out["layer"],
            "blamed": blamed,
            "blamed_in_violated": [
                bool(b is not None and b in c)
                for b, c in zip(blamed, violated_columns, strict=True)
            ],
            "group_violating": [bool(c) for c in group_columns],
            "blamed_in_group": [
                bool(b is not None and b in c)
                for b, c in zip(blamed, group_columns, strict=True)
            ],
            "nearest_real_distance": nearest_real_distance(model, synthetic),
        }
    )
    for layer, p in result["layer_pvalues"].items():
        frame[f"p_{layer}"] = np.asarray(p, dtype=float)
    return frame


MIN_CASES = 10  # a per-seed rate or ROC-AUC needs this many rows per class
LAYER_SCORES = {"hif": "score", "lse": "p_lse", "nic": "p_nic", "rules": "p_rules"}


def _rate(flags: pd.Series, mask: pd.Series) -> float:
    return float(flags[mask].mean()) if mask.sum() >= MIN_CASES else np.nan


def _auc(labels: pd.Series, score: pd.Series) -> float:
    if min(labels.sum(), (~labels).sum()) < MIN_CASES:
        return np.nan
    return float(roc_auc_score(labels, score))


def _chance(columns: pd.Series, mask: pd.Series, n_columns: int) -> float:
    """Attribution a column drawn uniformly at random would reach: the mean
    share of the table's columns that lie in the violated set."""
    if mask.sum() < MIN_CASES:
        return np.nan
    sizes = columns[mask].fillna("").map(lambda c: len(c.split("|")) if c else 0)
    return float((sizes / n_columns).mean())


def per_seed(raw: pd.DataFrame, n_columns: dict[str, int]) -> pd.DataFrame:
    """One line per dataset, generator and seed; rates on fewer than
    ``MIN_CASES`` rows (and ROC-AUC with a class that small) are left out.
    ``n_columns`` gives each table's column count, for the chance level of
    attribution."""
    size = pd.cut(
        raw["max_relative_error"].fillna(np.inf),
        SIZE_BINS,
        labels=SIZE_LABELS,
        include_lowest=True,
    )
    raw = raw.assign(size_bin=size.astype(str))
    rows = []
    for (dataset, generator, seed), g in raw.groupby(
        ["dataset", "generator", "seed"], sort=False
    ):
        viol, flag = g["violating"].astype(bool), g["flag"].astype(bool)
        row = {
            "dataset": dataset,
            "generator": generator,
            "seed": seed,
            "violation_rate": float(viol.mean()),
            "recall": _rate(flag, viol),
            "attribution": _rate(g["blamed_in_violated"], viol & flag),
            "attribution_chance": _chance(
                g["violated_columns"], viol & flag, n_columns[dataset]
            ),
            "error_below_1pct": _rate(g["max_relative_error"] < 0.01, viol),
            "error_below_5pct": _rate(g["max_relative_error"] < 0.05, viol),
            "error_median": float(g.loc[viol, "max_relative_error"].median()),
            "satisfying_flag_rate": _rate(flag, ~viol),
            "satisfying_trivial_share": _rate(g["trivially_satisfying"], ~viol),
            "distance_satisfying": float(g.loc[~viol, "nearest_real_distance"].median())
            if (~viol).sum() >= MIN_CASES
            else np.nan,
            "distance_violating": float(g.loc[viol, "nearest_real_distance"].median()),
        }
        for k, bin_label in enumerate(SIZE_LABELS[1:]):
            in_bin = viol & (g["size_bin"] == bin_label)
            row[f"n_size{k}"] = int(in_bin.sum())
            row[f"recall_size{k}"] = _rate(flag, in_bin)
        if "group_violating" in g and RULE_SETS[dataset].groups:
            pair = g["group_violating"].astype(bool)
            row["pairing_rate"] = float(pair.mean())
            row["pairing_recall"] = _rate(flag, pair)
            row["pairing_attribution"] = _rate(g["blamed_in_group"], pair & flag)
            row["pairing_attribution_chance"] = (
                len({c for grp in RULE_SETS[dataset].groups for c in grp})
                / n_columns[dataset]
                if (pair & flag).sum() >= MIN_CASES
                else np.nan
            )
            for name, col in LAYER_SCORES.items():
                score = g[col] if name == "hif" else 1.0 - g[col]
                row[f"pairing_auc_{name}"] = _auc(pair, score)
        rows.append(row)
    return pd.DataFrame(rows)


def table_columns(datasets) -> dict[str, int]:
    """Column count of each table as audited."""
    return {d: benchmark_cohort(d, 2000, 42)[0].shape[1] for d in datasets}


def summarize(raw: pd.DataFrame) -> pd.DataFrame:
    seeds = per_seed(raw, table_columns(raw["dataset"].unique()))
    keys = ["dataset", "generator"]
    counts = [c for c in seeds if c.startswith("n_size")]
    metrics = [c for c in seeds if c not in {*keys, "seed", *counts}]
    summary = seed_summary(seeds, keys, metrics)
    totals = seeds.groupby(keys, sort=False)[counts].sum().reset_index()
    return summary.merge(totals, on=keys)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[1])
    parser.add_argument("--seeds", type=int, default=N_SEEDS)
    parser.add_argument("--rows", type=int, default=2000)
    parser.add_argument("--generators", nargs="+", default=GENERATORS)
    parser.add_argument("--datasets", nargs="+", default=list(IDENTITY_DATASETS))
    parser.add_argument("--output-dir", default="outputs")
    parser.add_argument(
        "--from-raw",
        action="store_true",
        help="recompute the summary from an existing raw file",
    )
    args = parser.parse_args()
    out_dir = Path(args.output_dir)
    raw_path = out_dir / "identity_violation_detail_raw.csv.gz"
    if args.from_raw:
        summary = summarize(pd.read_csv(raw_path))
        summary.to_csv(out_dir / "identity_violation_detail_summary.csv", index=False)
        print(summary.to_string(index=False))
        return

    frames = []
    for dataset in args.datasets:
        for generator in args.generators:
            for seed in range(42, 42 + args.seeds):
                frames.append(run_seed(dataset, generator, seed, args.rows))
                print(f"  {dataset}/{generator} seed {seed} done", flush=True)
    raw = pd.concat(frames, ignore_index=True)
    out_dir.mkdir(parents=True, exist_ok=True)
    raw.to_csv(raw_path, index=False)
    summary = summarize(raw)
    summary.to_csv(out_dir / "identity_violation_detail_summary.csv", index=False)
    print(summary.to_string(index=False))


if __name__ == "__main__":
    main()
