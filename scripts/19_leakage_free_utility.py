"""Leakage-free TSTR evaluation for HIF filtering.

For every seed, the real cohort is split before generator or auditor fitting.
The generator and HIF see only the training partition; synthetic-trained
downstream models are evaluated only on the untouched real test partition.

Each filter (HIF, and rules mined on the training split) is compared with the
unfiltered cohort and with a random filter that keeps as many rows (mean of
``RANDOM_FILTER_DRAWS`` draws), so a gain cannot come from retention alone;
a model trained on the real training rows gives the reference F1.

Example:
    python scripts/19_leakage_free_utility.py \
        --dataset census_acs --target household_income \
        --generator gaussian_copula --rows 2000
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
    random_filter_utility,
    rule_mask,
    utility_cohort,
    utility_metrics_on_holdout,
)

FILTERS = ("hif", "rules")  # HIF and the rules-only baseline


def _paired(a: pd.Series, b: pd.Series) -> dict:
    """Mean of a - b over seeds with both, its 95% t-interval and paired p."""
    valid = a.notna() & b.notna()
    delta = (a - b)[valid]
    n = int(valid.sum())
    if n < 2:
        return {
            "n": n,
            "mean": delta.mean(),
            "ci_low": np.nan,
            "ci_high": np.nan,
            "p": np.nan,
        }
    low, high = stats.t.interval(0.95, n - 1, loc=delta.mean(), scale=stats.sem(delta))
    return {
        "n": n,
        "mean": delta.mean(),
        "ci_low": low,
        "ci_high": high,
        "p": stats.ttest_rel(a[valid], b[valid]).pvalue,
    }


def _paired_summary(raw: pd.DataFrame) -> pd.DataFrame:
    """Paired F1 change of each filter against the unfiltered cohort and
    against a random filter that keeps as many rows."""
    out = []
    for name in FILTERS:
        filtered = raw[f"f1_{name}"]
        row = {
            "filter": name,
            "f1_real_mean": raw["f1_real"].mean(),
            "f1_full_mean": raw["f1_full"].mean(),
            "f1_filtered_mean": filtered.mean(),
            "f1_random_mean": raw[f"f1_random_{name}"].mean(),
            "retention_mean_pct": raw[f"retention_{name}_pct"].mean(),
        }
        for label, other in (
            ("full", raw["f1_full"]),
            ("random", raw[f"f1_random_{name}"]),
        ):
            row.update(
                {f"vs_{label}_{k}": v for k, v in _paired(filtered, other).items()}
            )
        out.append(row)
    return pd.DataFrame(out)


def run_experiment(
    dataset_id: str,
    target: str,
    generator_type: str,
    n_rows: int,
    n_seeds: int,
    test_size: float,
    output_dir: Path,
    overwrite: bool = False,
    seed_start: int = 42,
) -> tuple[Path, Path]:
    """Run one generator--dataset leakage-free utility configuration."""
    if not 0.0 < test_size < 1.0:
        raise ValueError("test_size must be strictly between 0 and 1")

    output_dir.mkdir(parents=True, exist_ok=True)
    stem = f"leakage_free_{dataset_id}_{generator_type}_{target}"
    raw_path = output_dir / f"{stem}_raw.csv"
    summary_path = output_dir / f"{stem}_summary.csv"
    if summary_path.exists() and not raw_path.exists():
        raise FileExistsError(
            f"Found summary without raw checkpoint; inspect before rerunning: {summary_path}"
        )
    if raw_path.exists() and not overwrite:
        existing = pd.read_csv(raw_path)
        required = {
            "dataset",
            "target",
            "generator",
            "seed",
            "test_size",
            "requested_n_rows",
            "f1_real",
            *(f"f1_random_{name}" for name in FILTERS),
        }
        if not required.issubset(existing.columns):
            raise ValueError(
                f"Raw checkpoint has an incompatible schema (rerun with "
                f"--overwrite): {raw_path}"
            )
        if not (
            (existing["dataset"] == dataset_id).all()
            and (existing["target"] == target).all()
            and (existing["generator"] == generator_type).all()
            and (existing["requested_n_rows"] == n_rows).all()
            and (existing["test_size"] == test_size).all()
        ):
            raise ValueError(
                f"Raw checkpoint belongs to another experiment: {raw_path}"
            )
        rows: list[dict[str, float | int | str]] = existing.to_dict("records")
    else:
        rows = []
    completed_seeds = {int(row["seed"]) for row in rows}

    for seed_offset in range(n_seeds):
        seed = seed_start + seed_offset
        if seed in completed_seeds:
            print(f"seed={seed} already checkpointed; skipping", flush=True)
            continue
        # Split before any fitting; the synthetic cohort has the size of the
        # full real sample (2,000 for capped benchmarks, else the table size).
        train_real, test_real, n_synthetic = utility_cohort(
            dataset_id, target, n_rows, seed, test_size
        )
        synthetic = generate(train_real, n_synthetic, seed, generator_type)
        columns = train_real.columns.intersection(synthetic.columns).tolist()
        synthetic = synthetic[columns].copy()
        if target not in synthetic.columns:
            raise ValueError(f"Generator output is missing target '{target}'")

        hif_result = audit_hif(train_real, synthetic, seed=seed)
        keep = {
            "hif": ~np.asarray(hif_result["row_flags"], dtype=bool),
            # Rules-only baseline: rules mined on the real training split.
            "rules": rule_mask(train_real, synthetic) < 0.5,
        }
        full = utility_metrics_on_holdout(
            train_real, synthetic, test_real, target, seed
        )
        # Reference: a model trained on the real training rows themselves.
        on_real = utility_metrics_on_holdout(
            train_real, train_real, test_real, target, seed
        )
        filtered, retention, random_f1 = {}, {}, {}
        for name, mask in keep.items():
            kept = synthetic.loc[mask].reset_index(drop=True)
            retention[name] = len(kept) / len(synthetic) * 100
            # Control: a random filter keeping as many rows.
            random_f1[name] = random_filter_utility(
                train_real, synthetic, test_real, target, len(kept), seed
            )
            filtered[name] = (
                utility_metrics_on_holdout(train_real, kept, test_real, target, seed)
                if len(kept) >= 10
                else {"f1": np.nan, "accuracy": np.nan}
            )
        rows.append(
            {
                "dataset": dataset_id,
                "target": target,
                "generator": generator_type,
                "seed": seed,
                "requested_n_rows": n_rows,
                "n_real_total": n_synthetic,
                "n_real_train": len(train_real),
                "n_real_test": len(test_real),
                "n_synthetic": len(synthetic),
                "test_size": test_size,
                "hif_score": hif_result["hif_score"],
                "violation_rate": hif_result["violation_rate"],
                "f1_full": full["f1"],
                "accuracy_full": full["accuracy"],
                "f1_real": on_real["f1"],
                **{
                    key: value
                    for name in FILTERS
                    for key, value in (
                        (f"retention_{name}_pct", retention[name]),
                        (f"f1_{name}", filtered[name]["f1"]),
                        (f"accuracy_{name}", filtered[name]["accuracy"]),
                        (f"f1_random_{name}", random_f1[name]),
                    )
                },
            }
        )
        pd.DataFrame(rows).to_csv(raw_path, index=False)
        print(
            f"seed={seed} train={len(train_real)} test={len(test_real)} "
            f"full_f1={full['f1']:.3f} "
            + " ".join(
                f"{name}: f1={filtered[name]['f1']:.3f} (kept {retention[name]:.1f}%)"
                for name in FILTERS
            ),
            flush=True,
        )

    raw = pd.DataFrame(rows)
    _paired_summary(raw).to_csv(summary_path, index=False)
    return raw_path, summary_path


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Leakage-free HIF TSTR evaluation")
    parser.add_argument("--dataset", default="census_acs")
    parser.add_argument("--target", default="household_income")
    parser.add_argument(
        "--generator",
        default="gaussian_copula",
        choices=["gaussian_copula", "ctgan", "tvae", "vine"],
    )
    parser.add_argument("--rows", type=int, default=2000)
    parser.add_argument("--seeds", type=int, default=N_SEEDS_PAIRED)
    parser.add_argument("--test-size", type=float, default=0.30)
    parser.add_argument("--seed-start", type=int, default=42)
    parser.add_argument("--output-dir", default="outputs/leakage_free")
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()

    raw_output, summary_output = run_experiment(
        dataset_id=args.dataset,
        target=args.target,
        generator_type=args.generator,
        n_rows=args.rows,
        n_seeds=args.seeds,
        test_size=args.test_size,
        output_dir=Path(args.output_dir),
        overwrite=args.overwrite,
        seed_start=args.seed_start,
    )
    print(f"Raw results: {raw_output}")
    print(f"Summary: {summary_output}")
