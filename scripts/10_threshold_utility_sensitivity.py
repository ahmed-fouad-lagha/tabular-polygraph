"""
Experiment: Downstream-Utility Threshold Sensitivity (Q3).

Q: "How sensitive are the utility-recovery conclusions to HIF's operating
    point?"

Re-runs the integrity-filtered downstream F1 protocol on the utility-recovery
case (Census ACS, CTGAN, N=10 seeds).  HIF sets its flag threshold so that a
target fraction of held-out real rows is rejected (``target_frr``).  The sweep
re-thresholds one fitted audit per seed at ``target_frr in TARGET_FRRS`` using
the stored calibration validities (``calibration.flags_at_frr``), so every
operating point shares the same fitted auditor.

Leakage-free: each seed splits the real data before anything is fitted; the
generator, the rule miner and HIF see only the training split, and F1 is
measured on the untouched test split.  Larger ``target_frr`` =>
stricter filter => lower retention.

Run:
    python scripts/10_threshold_utility_sensitivity.py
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
    audit_hif,
    generate,
    rule_mask,
    utility_cohort,
    utility_metrics_on_holdout,
)
from tabular_polygraph.fidelity.hif.calibration import flags_at_frr

TARGET_FRRS = [0.01, 0.05, 0.10, 0.20]


def summarize(df: pd.DataFrame) -> pd.DataFrame:
    summary_rows = []
    for frr in TARGET_FRRS:
        # Pair by seed: keep only seeds where both arms have an F1.
        sub = df[df["target_frr"] == frr].dropna(subset=["full_f1", "filtered_f1"])
        full_f1 = sub["full_f1"].to_numpy()
        filtered_f1 = sub["filtered_f1"].to_numpy()
        diffs = filtered_f1 - full_f1
        if len(diffs) >= 3:
            _, p_ttest = stats.ttest_rel(full_f1, filtered_f1)
            try:
                _, p_wilcoxon = stats.wilcoxon(full_f1, filtered_f1)
            except ValueError:
                p_wilcoxon = np.nan
            ci_low, ci_high = stats.t.interval(
                0.95, len(diffs) - 1, loc=diffs.mean(), scale=stats.sem(diffs)
            )
        else:
            p_ttest, p_wilcoxon, ci_low, ci_high = np.nan, np.nan, np.nan, np.nan
        summary_rows.append(
            {
                "target_frr": frr,
                "filtered_f1": sub["filtered_f1"].mean(),
                "retention": sub["retention"].mean(),
                "delta_f1": diffs.mean() if len(diffs) else np.nan,
                "p_ttest": p_ttest,
                "p_wilcoxon": p_wilcoxon,
                "ci_low": ci_low,
                "ci_high": ci_high,
            }
        )
    return pd.DataFrame(summary_rows).round(4)


def run_threshold_sensitivity(
    dataset_id: str,
    target: str,
    n_rows: int,
    n_seeds: int,
    generator_type: str,
    output_dir: Path,
):
    print(f"Dataset: {dataset_id} | Generator: {generator_type} | Rows: {n_rows}")

    rows: list[dict] = []

    for seed_i in range(n_seeds):
        seed = 42 + seed_i
        real, test, n_synthetic = utility_cohort(dataset_id, target, n_rows, seed)
        syn = generate(real, n_synthetic, seed, generator_type)
        syn = syn[real.columns.intersection(syn.columns).tolist()]

        util_full = utility_metrics_on_holdout(real, syn, test, target, seed)
        rmask = rule_mask(real, syn)
        util_rule = utility_metrics_on_holdout(
            real, syn[rmask < 0.5], test, target, seed
        )

        hif_result = audit_hif(real, syn, seed=seed)

        for frr in TARGET_FRRS:
            mask = ~flags_at_frr(hif_result, frr)
            retention = float(mask.mean())
            util = (
                utility_metrics_on_holdout(real, syn[mask], test, target, seed)
                if mask.sum() >= 10
                else {"f1": np.nan, "accuracy": np.nan}
            )
            rows.append(
                {
                    "seed": seed,
                    "n_real_train": len(real),
                    "n_real_test": len(test),
                    "target_frr": frr,
                    "full_f1": util_full["f1"],
                    "rule_f1": util_rule["f1"],
                    "filtered_f1": util["f1"],
                    "retention": round(retention * 100, 2),
                }
            )
        print(
            f"  seed {seed}: full_f1={util_full['f1']:.3f} "
            + " ".join(
                f"| frr={frr}: f1={next(r['filtered_f1'] for r in rows if r['seed'] == seed and r['target_frr'] == frr):.3f} "
                f"ret={next(r['retention'] for r in rows if r['seed'] == seed and r['target_frr'] == frr):.0f}%"
                for frr in TARGET_FRRS
            )
        )

    df = pd.DataFrame(rows)
    output_dir.mkdir(parents=True, exist_ok=True)
    df.to_csv(output_dir / "threshold_utility_sensitivity_raw.csv", index=False)

    summary = summarize(df)
    summary.to_csv(
        output_dir / "threshold_utility_sensitivity_summary.csv", index=False
    )

    print("\n" + "=" * 90)
    print("Downstream-F1 sensitivity to HIF target FRR (mean over seeds)")
    print("=" * 90)
    print(
        f"{'target FRR':>10} | {'F1':>6} | {'retention':>9} | "
        f"{'delta_F1':>8} | {'p(ttest)':>8} | {'p(wilcox)':>9} | {'95% CI':>16}"
    )
    for _, r in summary.iterrows():
        ci = (
            f"[{r['ci_low']:.3f}, {r['ci_high']:.3f}]"
            if not np.isnan(r["ci_low"])
            else "N/A"
        )
        print(
            f"{r['target_frr']:>10} | {r['filtered_f1']:>6.3f} | {r['retention']:>8.1f}% | "
            f"{r['delta_f1']:>+8.3f} | {r['p_ttest']:>8.4f} | {r['p_wilcoxon']:>9.4f} | {ci:>16}"
        )
    full_f1 = df["full_f1"].dropna().mean()
    print(f"  full cohort F1 (reference): {full_f1:.3f}")
    print(f"\nResults saved to {output_dir}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Downstream-F1 sensitivity to the HIF operating point (Q3)"
    )
    parser.add_argument("--dataset", default="census_acs")
    parser.add_argument("--target", default="household_income")
    parser.add_argument("--rows", type=int, default=2000)
    parser.add_argument("--seeds", type=int, default=N_SEEDS_PAIRED)
    parser.add_argument("--generator", default="ctgan")
    parser.add_argument("--output-dir", default="outputs")
    args = parser.parse_args()

    run_threshold_sensitivity(
        dataset_id=args.dataset,
        target=args.target,
        n_rows=args.rows,
        n_seeds=args.seeds,
        generator_type=args.generator,
        output_dir=Path(args.output_dir),
    )
