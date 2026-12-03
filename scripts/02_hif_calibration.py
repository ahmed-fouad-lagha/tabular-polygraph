"""
Experiment: HIF Calibration & Differential Diagnostic (ported to current API).

Two protocols:
  1. ``permutation`` — the benchmark protocol: shuffle values of
     a column across rows at corruption rate eta. Preserves column marginals but
     necessarily breaks pairwise correlations.
  2. ``conditional_swap`` — targeted row-level conditional violations: replace
     the most-correlated numeric feature of a fraction of rows with a value drawn
     from the *opposite* half of the conditioning feature. Each value is still
     in-domain, so marginals survive, while the row-level joint is broken.

Records HIF, JCD, moment-matching, KS, and rule-violation rate per level.

Run:
    python scripts/02_hif_calibration.py --dataset census_acs --rows 2000 \
      --levels 0,0.1,0.2,0.4,0.6 --strategy permutation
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
from _corruptions import conditional_swap
from _exp_utils import (
    N_SEEDS,
    aggregate_metrics,
    audit_hif,
    full_cohort,
    generate,
    seed_summary,
)


def corrupt_permutation(
    syn: pd.DataFrame,
    cat_cols: list[str],
    num_cols: list[str],
    level: float,
    rng: np.random.Generator,
) -> pd.DataFrame:
    """Permute values within each column for a fraction of rows.

    Preserves each column's marginal distribution exactly while breaking the
    joint distribution (and, unavoidably, pairwise correlations).
    """
    if level <= 0.0:
        return syn.copy()
    out = syn.copy()
    for col in cat_cols + num_cols:
        if col not in out.columns:
            continue
        mask = rng.random(len(out)) < level
        n = int(mask.sum())
        if n <= 1:
            continue
        vals = out.loc[mask, col].values
        out.loc[mask, col] = rng.permutation(vals)
    return out


def _safe_spearman(x: np.ndarray, y: np.ndarray) -> tuple[float, float]:
    res = spearmanr(x, y)
    rho = float(np.asarray(getattr(res, "statistic", np.nan)).reshape(-1)[0])
    p = float(np.asarray(getattr(res, "pvalue", 1.0)).reshape(-1)[0])
    return rho, p  # NaN when a metric is constant: rho is undefined


def main() -> None:
    parser = argparse.ArgumentParser(description="HIF calibration experiment")
    parser.add_argument("--dataset", type=str, default="census_acs")
    parser.add_argument("--rows", type=int, default=2000)
    parser.add_argument(
        "--seeds", type=str, default=",".join(str(42 + i) for i in range(N_SEEDS))
    )
    parser.add_argument("--levels", type=str, default="0,0.1,0.2,0.4,0.6")
    parser.add_argument(
        "--strategy",
        type=str,
        default="permutation",
        choices=["permutation", "conditional_swap"],
    )
    parser.add_argument("--generator", type=str, default="gaussian_copula")
    parser.add_argument("--output-dir", type=str, default="outputs")
    args = parser.parse_args()

    seeds = [int(x.strip()) for x in args.seeds.split(",") if x.strip()]
    levels = [float(x.strip()) for x in args.levels.split(",") if x.strip()]

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    print("=" * 72)
    print(f"HIF CALIBRATION: strategy={args.strategy} dataset={args.dataset}")
    print("=" * 72)

    real = full_cohort(args.dataset, args.rows, seeds[0])
    cat_cols = [c for c in real.columns if not pd.api.types.is_numeric_dtype(real[c])]
    num_cols = [c for c in real.columns if pd.api.types.is_numeric_dtype(real[c])]
    print(f"Real rows: {len(real)} | num={num_cols} | cat={cat_cols}")

    rows: list[dict] = []
    for seed in seeds:
        print(f"\n[seed={seed}] generating base synthetic...", flush=True)
        real = full_cohort(args.dataset, args.rows, seed)
        base_syn = generate(real, args.rows, seed, args.generator)
        base_syn = base_syn[real.columns.intersection(base_syn.columns).tolist()]

        assoc_clean = aggregate_metrics(real, base_syn)["association_similarity"]

        for level in levels:
            rng = np.random.default_rng(seed * 1000 + int(round(level * 1000)))

            if args.strategy == "conditional_swap":
                syn, changed = conditional_swap(base_syn, real, level, rng)
                labels = changed.any(axis=1).to_numpy()
            else:
                syn = corrupt_permutation(base_syn, cat_cols, num_cols, level, rng)
                labels = np.zeros(len(syn), dtype=bool)

            hif = audit_hif(real, syn, seed=seed)
            agg = aggregate_metrics(real, syn)

            recall = (
                float(np.asarray(hif["row_flags"], dtype=bool)[labels].mean())
                if labels.sum()
                else np.nan
            )

            rows.append(
                {
                    "dataset": args.dataset,
                    "seed": seed,
                    "corruption_level": float(level),
                    "hif_score": hif["hif_score"],
                    "hif_violation_rate": hif["violation_rate"],
                    "association_similarity": agg["association_similarity"],
                    "moment_matching": agg["moment_matching"],
                    "ks_complement": agg["ks_complement"],
                    "rule_violation_rate": hif["rule_violation_rate"],
                    "recall": recall,
                    "association_similarity_delta": round(
                        float(agg["association_similarity"] - assoc_clean), 4
                    ),
                }
            )
            print(
                f"  level={level:>4.2f} | hif={hif['hif_score']:.4f} | "
                f"assoc={agg['association_similarity']:.4f} "
                f"(d={float(agg['association_similarity'] - assoc_clean):+.4f}) | "
                f"mm={agg['moment_matching']:.4f} | ks={agg['ks_complement']:.4f}",
                flush=True,
            )

    results = pd.DataFrame(rows).sort_values(["seed", "corruption_level"])

    # Monotonicity per metric: Spearman rho with the corruption level, per seed.
    metric_cols = [
        "hif_score",
        "association_similarity",
        "moment_matching",
        "ks_complement",
    ]
    mono = pd.DataFrame(
        [
            {
                "metric": metric,
                "seed": seed,
                "rho": _safe_spearman(
                    sub["corruption_level"].to_numpy(), sub[metric].to_numpy()
                )[0],
            }
            for metric in metric_cols
            for seed, sub in results.groupby("seed")
        ]
    )
    mono_summary = seed_summary(mono, ["metric"], ["rho"])

    print("\n" + "-" * 72)
    print("Monotonicity (Spearman rho with corruption level, mean over seeds)")
    print(mono_summary.to_string(index=False))
    print("-" * 72)

    stem = out_dir / f"hif_calibration_{args.strategy}_{args.dataset}"
    results.to_csv(f"{stem}.csv", index=False)
    seed_summary(results, ["corruption_level"], metric_cols).to_csv(
        f"{stem}_summary.csv", index=False
    )
    mono_summary.to_csv(f"{stem}_monotonicity.csv", index=False)
    print(f"Saved: {stem}*.csv")


if __name__ == "__main__":
    main()
