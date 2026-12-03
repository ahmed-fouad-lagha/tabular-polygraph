"""
Experiment: do the neural generators converge on the benchmark tables?

CTGAN and TVAE train for their published default of 300 epochs; TabDDPM runs
with the configuration its first author recommends for any dataset
(``DEFAULT_HYPERPARAMETERS``).  None is tuned on our data.  This script
checks that the cohorts the experiments use come from trained models.  Per
dataset and generator, the seed's benchmark cohort (``benchmark_cohort`` +
``generate``: the cached cohort script 03 uses) is checked four ways:

1. Training loss settled: change of the mean loss from the second-to-last to
   the last 10% of the trace, relative to the range the loss covered during
   training (``loss_settling``; near 0: flat).  CTGAN reports its generator
   and discriminator losses, TVAE its loss per epoch, TabDDPM its total loss
   per 100 steps.
2. Marginals: share of continuous synthetic values at the real min/max (a
   diverging model's values are clipped there) next to the real share, mean
   KS over continuous columns and mean total-variation distance over the
   others (``marginal_diagnostics``).
3. Coverage: alpha-precision and beta-recall of the synthetic rows against
   half of the training rows, next to the same scores of the other half of
   the training rows: what a perfect generator would get at this table size
   (``coverage_diagnostics``).
4. No copying: Gower distance from each synthetic row to its closest
   training row (DCR) against each training row's distance to its closest
   other training row, and the share of exact copies against the real
   duplicate share (``copy_diagnostics``).

Run:
    python scripts/24_generator_convergence.py
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import ks_2samp

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))

# ruff: noqa: E402
from _exp_utils import (
    BENCHMARK_DATASETS,
    benchmark_cohort,
    cohort_cache_path,
    generate,
)
from tabular_polygraph.fidelity.metrics.alpha_beta import AlphaBeta

GENERATORS = ("ctgan", "tvae", "tabddpm")
CONTINUOUS_MIN_UNIQUE = 20  # numeric columns with more distinct values


def _continuous(real: pd.DataFrame) -> list[str]:
    return [
        c
        for c in real.columns
        if pd.api.types.is_numeric_dtype(real[c])
        and real[c].nunique() > CONTINUOUS_MIN_UNIQUE
    ]


def loss_series(generator: str, trace: pd.DataFrame) -> dict[str, pd.Series]:
    """The cached loss trace as series indexed by epoch (CTGAN, TVAE) or step
    (TabDDPM)."""
    if generator == "ctgan":
        by_epoch = trace.set_index("Epoch")
        return {
            "loss": by_epoch["Generator Loss"],
            "disc_loss": by_epoch["Discriminator Loss"],
        }
    if generator == "tvae":
        return {"loss": trace.groupby("Epoch")["Loss"].mean()}
    if generator == "tabddpm":
        return {"loss": trace.set_index("step")["loss"]}
    raise ValueError(f"no loss trace for generator {generator!r}")


def loss_settling(series: pd.Series, tail: float = 0.1) -> dict:
    """Change of the mean loss from the second-to-last to the last ``tail``
    share of the trace, relative to the range the loss covered (near 0:
    settled).  Relative to the range, not the level, so it also works for
    losses near 0 or of either sign (a GAN's discriminator)."""
    k = max(int(len(series) * tail), 1)
    if len(series) < 2 * k:
        raise ValueError(f"loss trace too short: {len(series)} rows")
    last = series.iloc[-k:].mean()
    before = series.iloc[-2 * k : -k].mean()
    span = series.max() - series.min()
    return {
        "first": round(float(series.iloc[0]), 4),
        "last": round(float(last), 4),
        "tail_change": round(float((last - before) / span), 4) if span else 0.0,
    }


def marginal_diagnostics(real: pd.DataFrame, syn: pd.DataFrame) -> dict:
    """Divergence and marginal fit (see the module docstring, check 2)."""
    num = _continuous(real)
    other = [c for c in real.columns if c not in num]
    out = {"share_at_min_or_max": np.nan, "real_share": np.nan, "mean_ks": np.nan}
    if num:

        def at_bounds(frame: pd.DataFrame) -> float:
            return float(
                np.mean(
                    [
                        (
                            (frame[c] >= real[c].max()) | (frame[c] <= real[c].min())
                        ).mean()
                        for c in num
                    ]
                )
            )

        out = {
            "share_at_min_or_max": round(at_bounds(syn), 4),
            "real_share": round(at_bounds(real), 4),
            "mean_ks": round(
                float(np.mean([ks_2samp(real[c], syn[c]).statistic for c in num])),
                4,
            ),
        }
    tv = [
        0.5
        * (
            real[c]
            .value_counts(normalize=True)
            .sub(syn[c].value_counts(normalize=True), fill_value=0)
            .abs()
            .sum()
        )
        for c in other
    ]
    out["mean_tv"] = round(float(np.mean(tv)), 4) if tv else np.nan
    return out


def _gower_encode(train: pd.DataFrame, frame: pd.DataFrame):
    """Numeric columns scaled by the training range; others as training codes
    (unseen levels -1)."""
    num = [c for c in train.columns if pd.api.types.is_numeric_dtype(train[c])]
    cat = [c for c in train.columns if c not in num]
    lo = train[num].min()
    span = (train[num].max() - lo).replace(0, 1.0)
    x_num = ((frame[num] - lo) / span).to_numpy(float)
    x_cat = (
        np.column_stack(
            [
                pd.Categorical(
                    frame[c].astype(str), categories=train[c].astype(str).unique()
                ).codes
                for c in cat
            ]
        )
        if cat
        else np.empty((len(frame), 0))
    )
    return x_num, x_cat


def nearest_gower(
    train: pd.DataFrame, frame: pd.DataFrame, exclude_self: bool = False, chunk=256
) -> np.ndarray:
    """Gower distance from each row of ``frame`` to its closest training row.

    With ``exclude_self`` (``frame`` is ``train``) a row's own position is
    skipped, so a row's distance is to its closest *other* training row.
    """
    t_num, t_cat = _gower_encode(train, train)
    f_num, f_cat = _gower_encode(train, frame)
    n_cols = t_num.shape[1] + t_cat.shape[1]
    out = np.empty(len(frame))
    for start in range(0, len(frame), chunk):
        stop = min(start + chunk, len(frame))
        d = np.abs(f_num[start:stop, None, :] - t_num[None]).sum(-1)
        d += (f_cat[start:stop, None, :] != t_cat[None]).sum(-1)
        d /= n_cols
        if exclude_self:
            d[np.arange(stop - start), np.arange(start, stop)] = np.inf
        out[start:stop] = d.min(axis=1)
    return out


def copy_diagnostics(train: pd.DataFrame, syn: pd.DataFrame) -> dict:
    """Closeness of synthetic rows to training rows (check 4).

    A training row's distance to its closest *other* training row is what a
    fresh draw from the same distribution would show.  ``closer_than_real``
    is the share of synthetic rows nearer to a training row than that
    distance is for half the training rows (``dcr_real_median``): about 0.5
    or less for a model that does not memorise, near 1 for one that copies.
    ``exact_copy_rate`` is compared with ``real_duplicate_rate``, the share
    of training rows with an exact duplicate (real tables can have them).
    A ratio of medians is not reported: with near-duplicate real rows the
    real median is close to 0 and the ratio says nothing.
    """
    syn_dcr = nearest_gower(train, syn[train.columns])
    real_dcr = nearest_gower(train, train, exclude_self=True)
    real_median = float(np.median(real_dcr))
    return {
        "exact_copy_rate": round(float(np.mean(syn_dcr == 0)), 4),
        "real_duplicate_rate": round(float(np.mean(real_dcr == 0)), 4),
        "dcr_syn_median": round(float(np.median(syn_dcr)), 4),
        "dcr_real_median": round(real_median, 4),
        "closer_than_real": round(float(np.mean(syn_dcr < real_median)), 4),
    }


def coverage_diagnostics(train: pd.DataFrame, syn: pd.DataFrame, seed: int) -> dict:
    """alpha-precision and beta-recall (check 3) of the synthetic rows and,
    as the reference, of held-out training rows, both against the same half
    of the training rows and at the same sample size."""
    half = train.sample(frac=0.5, random_state=seed)
    other = train.drop(half.index)
    columns = train.columns.tolist()
    metric = AlphaBeta(random_state=seed)
    synthetic = metric.compute(half, syn[columns], columns)
    reference = metric.compute(half, other, columns)

    def score(result: dict, key: str) -> float:  # None: too few rows
        return np.nan if result[key] is None else round(result[key], 4)

    return {
        "alpha_precision": score(synthetic, "alpha_precision"),
        "beta_recall": score(synthetic, "beta_recall"),
        "real_alpha_precision": score(reference, "alpha_precision"),
        "real_beta_recall": score(reference, "beta_recall"),
    }


def run_cell(dataset: str, generator: str, seed: int, n_rows: int) -> dict:
    train, _, n = benchmark_cohort(dataset, n_rows, seed)
    syn = generate(train, n, seed, generator)
    cache = cohort_cache_path(train, n, seed, generator)
    trace_path, meta_path = cache.with_suffix(".loss.csv"), cache.with_suffix(".json")
    for path in (trace_path, meta_path):
        if not path.exists():
            raise FileNotFoundError(
                f"{path} is missing: the check reads the loss trace and metadata "
                "that generate() caches next to the cohort (cache on, "
                "TP_SYNTH_CACHE not 0)"
            )
    trace = pd.read_csv(trace_path)
    meta = json.loads(meta_path.read_text())
    series = loss_series(generator, trace)
    losses = {
        f"{name}_{key}": value
        for name, s in series.items()
        for key, value in loss_settling(s).items()
    }
    budget = series["loss"].index.max() + (0 if generator == "tabddpm" else 1)
    return {
        "dataset": dataset,
        "generator": generator,
        "seed": seed,
        "rows": n_rows,
        "n_train": len(train),
        "budget": int(budget),
        "budget_unit": "steps" if generator == "tabddpm" else "epochs",
        **losses,
        **marginal_diagnostics(train, syn),
        **coverage_diagnostics(train, syn, seed),
        **copy_diagnostics(train, syn),
        "fit_minutes": (
            round(meta["fit_seconds"] / 60, 1) if meta.get("fit_seconds") else np.nan
        ),
        "device": meta.get("device"),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[1])
    parser.add_argument("--datasets", nargs="+", default=list(BENCHMARK_DATASETS))
    parser.add_argument("--generators", nargs="+", default=list(GENERATORS))
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--rows", type=int, default=2000)
    parser.add_argument("--output-dir", default="outputs")
    args = parser.parse_args()

    out = Path(args.output_dir) / "generator_convergence.csv"
    out.parent.mkdir(parents=True, exist_ok=True)
    rows = pd.read_csv(out).to_dict("records") if out.exists() else []
    finished = {(r["dataset"], r["generator"], r["seed"], r["rows"]) for r in rows}
    for dataset in args.datasets:
        for generator in args.generators:
            if (dataset, generator, args.seed, args.rows) in finished:
                continue
            rows.append(run_cell(dataset, generator, args.seed, args.rows))
            pd.DataFrame(rows).to_csv(out, index=False)  # checkpoint
            print(rows[-1], flush=True)
    print(pd.DataFrame(rows).to_string(index=False))


if __name__ == "__main__":
    main()
