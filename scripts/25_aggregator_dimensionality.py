"""
Experiment: HIF's aggregators across the number of attributes.

Does a product of layer scores collapse, or reject too many genuine rows, as
the table gets wider?  Only the width changes: per seed, nested column subsets
of one table (default Credit, 24 columns) of ``--widths`` columns, each with
the table's share of numeric columns (``column_subsets``).  For each width,
every aggregator of the full model (geometric, arithmetic, harmonic, product,
min, vote) is fitted and calibrated to ``TARGET_FRR`` on the same rows,
restricted to the subset, as in script 06 (``_detection.py``):

* calibration: the measured false-rejection rate on the untouched genuine
  evaluation rows (target ``TARGET_FRR``);
* detection: precision, recall, F1, ROC-AUC and PR-AUC of each error type
  planted into the evaluation rows.  The same rows are corrupted at every
  width; a corruption uses only the columns of the subset.

Writes ``aggregator_dimensionality_<dataset>_raw.csv`` (one row per seed,
width, aggregator, error type and level; resumes by seed), ``_summary.csv``
(detection) and ``_frr.csv`` (calibration), each with the mean over seeds,
standard error and 95% interval.

Run:
    python scripts/25_aggregator_dimensionality.py --dataset credit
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
from _detection import (
    AGGREGATOR_VARIANTS,
    detection_rows,
    split_real,
    variant_auditor,
)
from _exp_utils import N_SEEDS_PAIRED, full_cohort, seed_summary

WIDTHS = (4, 8, 12, 16, 24)
DETECTION_METRICS = ["roc_auc", "pr_auc", "precision", "recall", "f1"]


def _is_numeric(col: pd.Series) -> bool:
    return pd.api.types.is_numeric_dtype(col) and not pd.api.types.is_bool_dtype(col)


def column_subsets(
    real: pd.DataFrame, widths: tuple[int, ...], seed: int
) -> dict[int, list[str]]:
    """Nested column subsets, one per width, each with the table's share of
    numeric columns (at least two numeric and one categorical column when
    the table has them, so every error type applies).

    The numeric and the categorical columns are each shuffled once per seed
    and a subset takes the first columns of each, so a wider subset contains
    every narrower one.  Columns keep the table's order.
    """
    numeric = [c for c in real.columns if _is_numeric(real[c])]
    categorical = [c for c in real.columns if c not in numeric]
    rng = np.random.default_rng([seed, 25])
    numeric = [numeric[i] for i in rng.permutation(len(numeric))]
    categorical = [categorical[i] for i in rng.permutation(len(categorical))]
    out = {}
    for width in sorted(widths):
        if not 1 <= width <= real.shape[1]:
            raise ValueError(f"width {width} not in 1..{real.shape[1]}")
        n_num = round(width * len(numeric) / real.shape[1])
        n_num = max(n_num, min(2, len(numeric), width))
        n_num = min(n_num, width - min(1, len(categorical), width - 1))
        n_num = max(n_num, width - len(categorical))
        chosen = set(numeric[:n_num]) | set(categorical[: width - n_num])
        out[width] = [c for c in real.columns if c in chosen]
    return out


def run_seed(
    dataset: str, n_rows: int, seed: int, widths: tuple[int, ...], levels: list[float]
) -> list[dict]:
    real = full_cohort(dataset, n_rows, seed)
    model, cal, evaluation = split_real(real, seed)
    rows = []
    for width, cols in column_subsets(real, widths, seed).items():
        n_numeric = sum(_is_numeric(real[c]) for c in cols)
        for variant in AGGREGATOR_VARIANTS:
            hif = variant_auditor(variant, seed).fit(
                model[cols], calibration_data=cal[cols]
            )
            rows += [
                {
                    "seed": seed,
                    "rows": n_rows,
                    "width": width,
                    "n_numeric": n_numeric,
                    "variant": variant,
                }
                | row
                for row in detection_rows(
                    hif, model[cols], evaluation[cols], seed, levels
                )
            ]
        print(f"  seed {seed} width {width} done", flush=True)
    return rows


def check_resumable(
    raw: pd.DataFrame,
    n_rows: int,
    widths: tuple[int, ...],
    levels: list[float],
    path: Path,
) -> None:
    """Refuse to add seeds to a checkpoint written with other settings."""
    found = (set(raw["rows"]), set(raw["width"]), set(raw["level"]))
    wanted = ({n_rows}, set(widths), set(levels))
    if found != wanted:
        raise SystemExit(
            f"{path} was written with rows/widths/levels {found}, not {wanted}; "
            "remove it or rerun with the same settings."
        )


def summarize(raw: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Detection per (width, aggregator, error type, level) and calibration
    per (width, aggregator), over seeds."""
    detection = seed_summary(
        raw, ["width", "variant", "corruption", "level"], DETECTION_METRICS
    )
    per_fit = raw.drop_duplicates(["seed", "width", "variant"])
    calibration = seed_summary(per_fit, ["width", "variant"], ["genuine_frr"])
    return detection, calibration


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[1])
    parser.add_argument("--dataset", default="credit")
    parser.add_argument("--rows", type=int, default=2000)
    parser.add_argument("--seeds", type=int, default=N_SEEDS_PAIRED)
    parser.add_argument("--widths", type=int, nargs="+", default=list(WIDTHS))
    parser.add_argument("--corruption-levels", default="0.1,0.4")
    parser.add_argument("--output-dir", default="outputs")
    args = parser.parse_args()

    levels = [float(x) for x in args.corruption_levels.split(",") if x.strip()]
    widths = tuple(args.widths)
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    stem = out_dir / f"aggregator_dimensionality_{args.dataset}"
    raw_path = Path(f"{stem}_raw.csv")

    raw = pd.read_csv(raw_path) if raw_path.exists() else pd.DataFrame()
    if len(raw):
        check_resumable(raw, args.rows, widths, levels, raw_path)
    done = set(raw["seed"]) if len(raw) else set()
    for seed in range(42, 42 + args.seeds):
        if seed in done:
            continue
        rows = pd.DataFrame(run_seed(args.dataset, args.rows, seed, widths, levels))
        raw = pd.concat([raw, rows], ignore_index=True)
        raw.to_csv(raw_path, index=False)  # checkpoint

    detection, calibration = summarize(raw)
    detection.to_csv(f"{stem}_summary.csv", index=False)
    calibration.to_csv(f"{stem}_frr.csv", index=False)
    with pd.option_context("display.width", 200):
        print(calibration.to_string(index=False))
        print(
            detection.pivot_table(
                index="width", columns="variant", values="roc_auc_mean"
            ).round(3)
        )


if __name__ == "__main__":
    main()
