"""
Experiment: component and aggregator ablation of HIF, for detection and for
downstream utility, at a matched false-rejection rate.

Variants: every subset of the three layers (LSE, NIC, rules) with the default
geometric aggregation, and the full model with each other aggregator.  Every
variant is calibrated by split conformal to the same ``TARGET_FRR`` on held-out
real rows, so variants are compared at a matched rejection rate of genuine
data; the measured rate on untouched real rows is reported to show it.

* Detection (``--parts detection``): the protocol of script 05
  (``_detection.py``).  Per seed, every variant is fitted on the model rows and
  calibrated on the calibration rows; errors are planted into the genuine
  evaluation rows.  Reports precision, recall and F1 at the cut-off, ROC/PR-AUC
  and attribution accuracy.
* Utility (``--parts utility``): the leakage-free protocol.  Per seed the real
  sample is split into training and test rows before anything is fitted; the
  generator and every variant see only the training rows.  Reports macro-F1 on
  the test rows of a model trained on the variant-filtered synthetic rows, the
  retention, the same F1 after a random filter keeping as many rows (mean of
  ``RANDOM_DRAWS`` draws; this matches retention), F1 of the unfiltered
  cohort, and F1 of a model trained on the real training rows (reference).

Run:
    python scripts/06_component_ablation_study.py --dataset census_acs \
      --generator ctgan --corruption-levels 0.1,0.4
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
    ERROR_TYPES,
    TARGET_FRR,
    attribution_metrics,
    corrupt,
    detection_metrics,
    hif_outputs,
    split_real,
)
from _exp_utils import (
    N_SEEDS_PAIRED,
    UTILITY_TARGETS,
    full_cohort,
    generate,
    utility_cohort,
    utility_metrics_on_holdout,
)
from tabular_polygraph.fidelity.hif.auditor import HIFAuditor
from tabular_polygraph.fidelity.hif.orchestrator import build_hif_config

# name -> (ablation_mode, aggregation)
VARIANTS: dict[str, tuple[str, str]] = {
    "LSE": ("lse_only", "geometric"),
    "NIC": ("nic_only", "geometric"),
    "Rules": ("rules_only", "geometric"),
    "LSE+NIC": ("lse_nic", "geometric"),
    "LSE+Rules": ("lse_rules", "geometric"),
    "NIC+Rules": ("nic_rules", "geometric"),
    "Full (geometric)": ("full", "geometric"),
    "Full (arithmetic)": ("full", "arithmetic"),
    "Full (harmonic)": ("full", "harmonic"),
    "Full (product)": ("full", "product"),
    "Full (min)": ("full", "min"),
    "Full (vote)": ("full", "vote"),
}
RANDOM_DRAWS = 5


def auditor(variant: str, seed: int) -> HIFAuditor:
    mode, aggregation = VARIANTS[variant]
    return HIFAuditor(
        build_hif_config(
            random_state=seed,
            target_frr=TARGET_FRR,
            ablation_mode=mode,
            aggregation=aggregation,
        )
    )


def detection_seed(dataset: str, n_rows: int, seed: int, levels: list[float]):
    real = full_cohort(dataset, n_rows, seed)
    model, cal, evaluation = split_real(real, seed)
    rows = []
    for variant in VARIANTS:
        hif = auditor(variant, seed).fit(model, calibration_data=cal)
        genuine_frr = float(hif_outputs(hif.score(evaluation))["flags"].mean())
        for strategy in ERROR_TYPES:
            for level in levels:
                corrupted, changed = corrupt(
                    strategy, evaluation, model, evaluation, level, seed, "real"
                )
                out = hif_outputs(hif.score(corrupted))
                marked = changed.any(axis=1).to_numpy()
                rows.append(
                    {
                        "seed": seed,
                        "variant": variant,
                        "corruption": strategy,
                        "level": level,
                        "genuine_frr": genuine_frr,
                        **detection_metrics(
                            marked, out["flags"], out["scores"], "error"
                        ),
                        **(
                            attribution_metrics(changed, out["flags"], out["blamed"])
                            if strategy != "marginal_resampling"
                            else {}
                        ),
                    }
                )
        print(f"  detection seed {seed} {variant} done", flush=True)
    return rows


def random_filter_f1(train, syn, test, target, keep: int, seed: int) -> float:
    """Mean F1 after keeping ``keep`` synthetic rows chosen uniformly."""
    scores = []
    for draw in range(RANDOM_DRAWS):
        rng = np.random.default_rng([seed, draw])
        kept = syn.iloc[np.sort(rng.choice(len(syn), size=keep, replace=False))]
        scores.append(utility_metrics_on_holdout(train, kept, test, target, seed)["f1"])
    return float(np.nanmean(scores))


def utility_seed(dataset: str, n_rows: int, seed: int, generator: str):
    target, _ = UTILITY_TARGETS[dataset]
    train, test, n_synthetic = utility_cohort(dataset, target, n_rows, seed)
    syn = generate(train, n_synthetic, seed, generator)
    syn = syn[train.columns].reset_index(drop=True)
    base = {
        "seed": seed,
        "f1_full": utility_metrics_on_holdout(train, syn, test, target, seed)["f1"],
        "f1_real": utility_metrics_on_holdout(train, train, test, target, seed)["f1"],
    }
    rows = []
    for variant in VARIANTS:
        hif = auditor(variant, seed).fit(train)
        keep = ~hif_outputs(hif.score(syn))["flags"]
        filtered = syn[keep]
        enough = keep.sum() >= 10
        rows.append(
            {
                **base,
                "variant": variant,
                "retention": float(keep.mean()),
                "test_frr": float(hif_outputs(hif.score(test))["flags"].mean()),
                "f1_hif": utility_metrics_on_holdout(
                    train, filtered, test, target, seed
                )["f1"]
                if enough
                else np.nan,
                "f1_random": random_filter_f1(
                    train, syn, test, target, int(keep.sum()), seed
                )
                if enough
                else np.nan,
            }
        )
        print(f"  utility seed {seed} {variant} done", flush=True)
    return rows


def summarize(raw: pd.DataFrame, keys: list[str], metrics: list[str]) -> pd.DataFrame:
    grouped = raw.groupby(keys, sort=False)[metrics]
    return (
        pd.concat(
            [grouped.mean().add_suffix("_mean"), grouped.sem().add_suffix("_sem")],
            axis=1,
        )
        .round(4)
        .reset_index()
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[1])
    parser.add_argument("--dataset", default="census_acs")
    parser.add_argument("--rows", type=int, default=2000)
    parser.add_argument("--seeds", type=int, default=N_SEEDS_PAIRED)
    parser.add_argument("--generator", default="ctgan")
    parser.add_argument("--corruption-levels", default="0.1,0.4")
    parser.add_argument(
        "--parts",
        nargs="+",
        choices=("detection", "utility"),
        default=["detection", "utility"],
    )
    parser.add_argument("--output-dir", default="outputs")
    args = parser.parse_args()

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    seeds = range(42, 42 + args.seeds)
    levels = [float(x) for x in args.corruption_levels.split(",") if x.strip()]

    if "detection" in args.parts:
        raw = pd.DataFrame(
            [
                r
                for s in seeds
                for r in detection_seed(args.dataset, args.rows, s, levels)
            ]
        )
        stem = out_dir / f"ablation_detection_{args.dataset}"
        raw.to_csv(f"{stem}_raw.csv", index=False)
        metrics = [
            c
            for c in (
                "genuine_frr",
                "precision",
                "recall",
                "f1",
                "roc_auc",
                "pr_auc",
                "attribution_accuracy",
                "attribution_random",
            )
            if c in raw
        ]
        summarize(raw, ["corruption", "level", "variant"], metrics).to_csv(
            f"{stem}_summary.csv", index=False
        )

    if "utility" in args.parts:
        if args.dataset not in UTILITY_TARGETS:
            raise SystemExit(f"{args.dataset} has no utility target")
        raw = pd.DataFrame(
            [
                r
                for s in seeds
                for r in utility_seed(args.dataset, args.rows, s, args.generator)
            ]
        )
        raw["delta_vs_random"] = raw["f1_hif"] - raw["f1_random"]
        raw["delta_vs_full"] = raw["f1_hif"] - raw["f1_full"]
        stem = out_dir / f"ablation_utility_{args.dataset}_{args.generator}"
        raw.to_csv(f"{stem}_raw.csv", index=False)
        summary = summarize(
            raw,
            ["variant"],
            [
                "retention",
                "test_frr",
                "f1_hif",
                "f1_random",
                "f1_full",
                "f1_real",
                "delta_vs_random",
                "delta_vs_full",
            ],
        )
        summary.to_csv(f"{stem}_summary.csv", index=False)
        print(summary.to_string(index=False))
    print(f"\nResults saved to {out_dir}")


if __name__ == "__main__":
    main()
