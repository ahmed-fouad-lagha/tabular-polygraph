"""
Experiment: calibration of HIF's rule layer.

Per dataset and seed the real sample is split into model, calibration and
evaluation rows (``_detection.split_real``); HIF is fitted on the model rows
and calibrated on the calibration rows.  Three questions:

1. Are rule confidences calibrated?  For every mined rule: support and
   confidence on the mining rows, the held-out confidence its penalty uses
   (estimated on a quarter of the fitting rows), and its matches and
   violations on the fresh genuine evaluation rows
   (``HIFAuditor.rule_statistics``).  Few fresh rows match any one rule, so
   calibration is checked pooled: violations predicted by the held-out (and
   by the mining) confidences against violations observed.
2. What false-rejection rate do the rules imply together?  The share of fresh
   genuine rows that break at least one rule (what an uncalibrated hard veto
   would reject), next to HIF's measured false-rejection rate after conformal
   calibration and the rate at which the rule layer alone falls below the
   target.
3. Hard veto or confidence-aware penalty?  HIF with each rule penalty
   (``veto``: any violation; ``surprise``: sum of -log(1 - held-out
   confidence) over violated rules), both calibrated to ``TARGET_FRR``:
   measured false-rejection rate and detection of planted errors in the
   evaluation rows (recall at the cut-off, ROC-AUC).

Run:
    python scripts/23_rule_calibration_report.py --datasets census_acs adult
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
from _detection import (
    ERROR_TYPES,
    TARGET_FRR,
    corrupt,
    detection_metrics,
    hif_outputs,
    split_real,
)
from _exp_utils import BENCHMARK_DATASETS, N_SEEDS, full_cohort
from tabular_polygraph.fidelity.hif.auditor import HIFAuditor
from tabular_polygraph.fidelity.hif.orchestrator import build_hif_config

PENALTIES = ("surprise", "veto")
ERROR_LEVEL = 0.4


def run_seed(dataset: str, n_rows: int, seed: int) -> tuple[list[dict], pd.DataFrame]:
    real = full_cohort(dataset, n_rows, seed)
    model, cal, evaluation = split_real(real, seed)
    results, rule_table = [], pd.DataFrame()
    for penalty in PENALTIES:
        hif = HIFAuditor(
            build_hif_config(
                random_state=seed, target_frr=TARGET_FRR, rule_penalty=penalty
            )
        ).fit(model, calibration_data=cal)
        if penalty == PENALTIES[0]:  # the rules do not depend on the penalty
            rule_table = hif.rule_statistics(evaluation).assign(
                dataset=dataset, seed=seed
            )
        clean = hif.score(evaluation)
        row = {
            "dataset": dataset,
            "seed": seed,
            "penalty": penalty,
            "n_rules": clean["num_rules_mined"],
            "n_evaluation": len(evaluation),
            "any_rule_violated_rate": clean["num_rule_violations"] / len(evaluation),
            "rule_layer_rate": clean["rule_violation_rate"],
            "hif_frr": float(hif_outputs(clean)["flags"].mean()),
        }
        for strategy in ERROR_TYPES:
            corrupted, changed = corrupt(
                strategy, evaluation, model, evaluation, ERROR_LEVEL, seed, "real"
            )
            out = hif_outputs(hif.score(corrupted))
            metrics = detection_metrics(
                changed.any(axis=1).to_numpy(), out["flags"], out["scores"], "error"
            )
            row[f"{strategy}_recall"] = metrics["recall"]
            row[f"{strategy}_roc_auc"] = metrics["roc_auc"]
        results.append(row)
    return results, rule_table


def calibration_check(rules: pd.DataFrame) -> pd.DataFrame:
    """Per dataset, pooled over rules and seeds: violations on fresh genuine
    rows predicted by the held-out confidences, and by the mining
    confidences, against the violations observed.

    Rules are narrow (a handful of fresh rows match each), so per-rule
    confidences cannot be checked one by one; the pooled counts can.
    """
    used = rules.assign(
        expected_holdout=rules["matches"] * (1.0 - rules["holdout_confidence"]),
        expected_mining=rules["matches"] * (1.0 - rules["confidence"]),
    )
    return (
        used.groupby("dataset")
        .agg(
            rules=("matches", "size"),
            median_support=("support", "median"),
            median_fresh_matches=("matches", "median"),
            fresh_matches=("matches", "sum"),
            observed_violations=("violations", "sum"),
            expected_by_holdout_confidence=("expected_holdout", "sum"),
            expected_by_mining_confidence=("expected_mining", "sum"),
        )
        .round(2)
        .reset_index()
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[1])
    parser.add_argument("--datasets", nargs="+", default=list(BENCHMARK_DATASETS))
    parser.add_argument("--rows", type=int, default=2000)
    parser.add_argument("--seeds", type=int, default=N_SEEDS)
    parser.add_argument("--output-dir", default="outputs")
    args = parser.parse_args()

    results, tables = [], []
    for dataset in args.datasets:
        for seed in range(42, 42 + args.seeds):
            r, t = run_seed(dataset, args.rows, seed)
            results += r
            tables.append(t)
            print(f"  {dataset} seed {seed} done", flush=True)

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    raw = pd.DataFrame(results)
    rules = pd.concat(tables, ignore_index=True)
    raw.to_csv(out_dir / "rule_calibration_raw.csv", index=False)
    rules.to_csv(out_dir / "rule_calibration_rules.csv", index=False)
    metrics = [c for c in raw.columns if c not in ("dataset", "seed", "penalty")]
    summary = raw.groupby(["dataset", "penalty"], sort=False)[metrics].mean().round(4)
    summary.reset_index().to_csv(out_dir / "rule_calibration_summary.csv", index=False)
    check = calibration_check(rules)
    check.to_csv(out_dir / "rule_calibration_check.csv", index=False)
    with pd.option_context("display.width", 200):
        print(summary.to_string())
        print(check.to_string(index=False))


if __name__ == "__main__":
    main()
