"""
Experiment: cross-architecture benchmark of HIF against standard metrics.

Runs datasets x generators x seeds.  Each cell scores the synthetic cohort
with the cohort-level fidelity metrics (KS and TV complements, association
similarity, moment matching, alpha-precision / beta-recall) and HIF, and,
where the dataset has a utility target, downstream F1 of the full and the
HIF-filtered cohort on a held-out real test split (``benchmark_cohort``).

Run:
    python scripts/03_cross_architecture_benchmark.py --rows 2000 \
      --generators gaussian,vine,ctgan,tvae,tabddpm
"""

from __future__ import annotations

import argparse
import sys
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))

# ruff: noqa: E402
from _exp_utils import (
    BENCHMARK_DATASETS,
    N_SEEDS_PAIRED,
    UTILITY_TARGETS,
    aggregate_metrics,
    audit_hif,
    benchmark_cohort,
    generate,
    utility_metrics_on_holdout,
)

# (dataset, utility target or None, task or None): every benchmark is
# audited; downstream utility only where the dataset has a genuine target.
DATASETS = [(ds, *UTILITY_TARGETS.get(ds, (None, None))) for ds in BENCHMARK_DATASETS]


def _run_cell(
    ds_id: str,
    target: str | None,
    task: str | None,
    gen_name: str,
    seed: int,
    n_rows: int,
) -> dict:
    """Score a single dataset-generator-seed cell (errors propagate).

    Datasets with a utility target are split before anything is fitted: the
    generator, the fidelity metrics and HIF see only the real training split,
    and downstream F1 is measured on the untouched real test split.
    """
    real, test, n_synthetic = benchmark_cohort(ds_id, n_rows, seed)
    syn = generate(real, n_synthetic, seed, gen_name)
    syn = syn[real.columns.intersection(syn.columns).tolist()]

    agg = aggregate_metrics(real, syn, seed)
    hif_res = audit_hif(real, syn, seed=seed)

    syn_filtered = syn[~np.asarray(hif_res["row_flags"], dtype=bool)]
    no_utility = {"f1": np.nan, "accuracy": np.nan}
    if test is None:
        util_full = util_hif = no_utility
    else:
        util_full = utility_metrics_on_holdout(real, syn, test, target, seed)
        util_hif = (
            utility_metrics_on_holdout(real, syn_filtered, test, target, seed)
            if len(syn_filtered) >= 10
            else no_utility
        )
    retention = len(syn_filtered) / len(syn) * 100

    return {
        "dataset": ds_id,
        "target": target,
        "task": task,
        "generator": gen_name,
        "seed": seed,
        "n_real_train": len(real),
        "n_real_test": 0 if test is None else len(test),
        "retention_pct": round(retention, 1),
        "ks_complement": agg["ks_complement"],
        "association_similarity": agg["association_similarity"],
        "moment_matching": agg["moment_matching"],
        "tv_complement": agg["tv_complement"],
        "alpha_precision": agg.get("alpha_precision", np.nan),
        "beta_recall": agg.get("beta_recall", np.nan),
        "hif_score": hif_res["hif_score"],
        "violation_rate": hif_res["violation_rate"],
        "lse_violation_rate": hif_res["lse_violation_rate"],
        "nic_violation_rate": hif_res.get("nic_violation_rate", 0.0),
        "rule_violation_rate": hif_res.get("rule_violation_rate", 0.0),
        "f1_full": util_full["f1"],
        "f1_hif": util_hif["f1"],
    }


def _attempt_cell(cell: tuple) -> tuple[dict | None, dict | None]:
    """(result, None) or (None, failure record); picklable for the pool."""
    try:
        return _run_cell(*cell), None
    except Exception as exc:  # recorded separately and retried on resume
        ds_id, _, _, gen_name, seed, _ = cell
        failure = {
            "dataset": ds_id,
            "generator": gen_name,
            "seed": seed,
            "error": f"{type(exc).__name__}: {exc}",
        }
        return None, failure


def _done_cells(csv_path: Path) -> set[tuple]:
    """Cells already in the results file (failures live elsewhere)."""
    if not csv_path.exists():
        return set()
    df = pd.read_csv(csv_path, usecols=["dataset", "generator", "seed"])
    return {(r.dataset, r.generator, int(r.seed)) for r in df.itertuples()}


def _append_row(csv_path: Path, row: dict) -> None:
    """Append one row; the file's header must match the row's columns."""
    if csv_path.exists():
        header = pd.read_csv(csv_path, nrows=0).columns.tolist()
        if header != list(row):
            raise RuntimeError(
                f"{csv_path.name} has columns {header}, row has {list(row)}"
            )
    pd.DataFrame([row]).to_csv(
        csv_path, mode="a", header=not csv_path.exists(), index=False
    )


def run_benchmark(
    datasets: list[tuple[str, str | None, str | None]],
    generator_names: list[str],
    n_seeds: int,
    n_rows: int,
    output_dir: Path,
    workers: int = 1,
):
    output_dir.mkdir(parents=True, exist_ok=True)
    csv_path = output_dir / "full_benchmark.csv"
    cells = [
        (ds_id, target, task, gen_name, 42 + seed_i, n_rows)
        for ds_id, target, task in datasets
        for gen_name in generator_names
        for seed_i in range(n_seeds)
    ]
    already = _done_cells(csv_path)
    cells = [c for c in cells if (c[0], c[3], c[4]) not in already]
    if already:
        print(
            f"  resuming: {len(already)} cells already in {csv_path.name}", flush=True
        )

    errors_path = output_dir / "full_benchmark_errors.csv"
    failures: list[dict] = []

    def record(i: int, outcome: tuple[dict | None, dict | None]) -> None:
        result, failure = outcome
        if result is not None:
            _append_row(csv_path, result)
            label = (
                f"{result['dataset']}/{result['generator']} seed={result['seed']} ok"
            )
        else:
            failures.append(failure)
            _append_row(errors_path, failure)
            label = (
                f"{failure['dataset']}/{failure['generator']} seed={failure['seed']} "
                f"FAILED ({failure['error']})"
            )
        print(f"  [{i}/{len(cells)}] {label}", flush=True)

    if workers > 1 and len(cells) > 1:
        with ProcessPoolExecutor(max_workers=workers) as pool:
            futures = [pool.submit(_attempt_cell, c) for c in cells]
            for i, fut in enumerate(as_completed(futures), start=1):
                record(i, fut.result())
    else:
        for i, c in enumerate(cells, start=1):
            record(i, _attempt_cell(c))

    if not csv_path.exists():
        raise SystemExit(
            f"No results; {len(failures)} cell(s) failed (see {errors_path})"
        )

    df = pd.read_csv(csv_path)

    summary = (
        df.groupby(["dataset", "generator"])
        .agg(
            ks_complement_mean=("ks_complement", "mean"),
            ks_complement_std=("ks_complement", "std"),
            alpha_mean=("alpha_precision", "mean"),
            alpha_std=("alpha_precision", "std"),
            beta_mean=("beta_recall", "mean"),
            beta_std=("beta_recall", "std"),
            hif_mean=("hif_score", "mean"),
            hif_std=("hif_score", "std"),
            viol_mean=("violation_rate", "mean"),
            viol_std=("violation_rate", "std"),
            f1_full_mean=("f1_full", "mean"),
            f1_full_std=("f1_full", "std"),
            f1_hif_mean=("f1_hif", "mean"),
            f1_hif_std=("f1_hif", "std"),
            retention_mean=("retention_pct", "mean"),
        )
        .round(4)
        .reset_index()
    )
    summary.to_csv(output_dir / "full_benchmark_summary.csv", index=False)

    print("\n\n" + "=" * 100)
    print("Full Benchmark (Mean ± SD over seeds)")
    print("=" * 100)
    print(
        "| Dataset | Generator | KS (Mean ± SD) | alpha (Mean ± SD) | beta (Mean ± SD) | HIF (Mean ± SD) | Viol% (Mean ± SD) |"
    )
    print("|---|---|---|---|---|---|---|")
    for _, r in summary.iterrows():
        print(
            f"| {r['dataset']} | {r['generator']} | "
            f"{r['ks_complement_mean']:.3f} ± {r['ks_complement_std']:.3f} | "
            f"{r['alpha_mean']:.3f} ± {r['alpha_std']:.3f} | "
            f"{r['beta_mean']:.3f} ± {r['beta_std']:.3f} | "
            f"{r['hif_mean']:.3f} ± {r['hif_std']:.3f} | "
            f"{r['viol_mean'] * 100:.1f} ± {r['viol_std'] * 100:.1f}% |"
        )

    print(f"\nResults saved to {output_dir}")
    if failures:
        raise SystemExit(
            f"{len(failures)} cell(s) failed (see {errors_path.name}); "
            "rerun to retry them."
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Full benchmark")
    parser.add_argument("--rows", type=int, default=2000)
    parser.add_argument("--seeds", type=int, default=N_SEEDS_PAIRED)
    parser.add_argument(
        "--generators",
        default="gaussian,vine",
        help="Comma-separated: gaussian,vine,ctgan,tvae,tabddpm",
    )
    parser.add_argument("--output-dir", default="outputs")
    parser.add_argument("--workers", type=int, default=1)
    args = parser.parse_args()

    run_benchmark(
        datasets=DATASETS,
        generator_names=[g.strip() for g in args.generators.split(",") if g.strip()],
        n_seeds=args.seeds,
        n_rows=args.rows,
        output_dir=Path(args.output_dir),
        workers=args.workers,
    )
