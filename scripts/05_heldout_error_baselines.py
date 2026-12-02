"""
Experiment: planted errors and negative controls, every detector at the same
false-rejection rate.

Per seed the real sample is split into model rows (60%), calibration rows
(20%) and evaluation rows (20%).  HIF and every baseline (``_baselines``:
Isolation Forest, LOF, Gaussian mixture, FRaC, ALSO, Data-SUITE, the rule
checks of Long et al.) are fitted on the model rows and calibrated on the same
calibration rows, so all flag at ``TARGET_FRR`` of genuine rows; nothing is
told the corruption rate.

Two cohorts receive planted corruptions (``_corruptions.py``):

* ``real`` (primary): the evaluation rows themselves.  Every unmodified row
  is a genuine record, so precision, recall and specificity are measured
  against verified-valid negatives.
* ``synthetic``: Gaussian-copula rows generated from the model rows, as
  synthetic data is audited in practice.  Unmodified rows are not verified
  valid (the copula itself can break dependencies), so these numbers measure
  discrimination of the planted change.  The negative controls run here:
  ``near_duplicate`` and ``real_shifted`` (genuine evaluation rows from a
  shifted subpopulation) should be flagged no more often than genuine rows.

Reported per (cohort, corruption, level, method): precision, recall and F1 at
the calibrated cut-off, ROC-AUC and PR-AUC of the score, flag rates of marked
and unmarked rows, and, for methods that name a column, attribution accuracy:
the share of flagged corrupted rows whose blamed column is one the corruption
changed, next to the rate a random column would achieve.  The untouched
evaluation rows also give each method's measured false-rejection rate, and
for HIF the layer behind each of those flags.

Run:
    python scripts/05_heldout_error_baselines.py --dataset census_acs \
      --corruption-levels 0.1,0.4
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
from _baselines import (
    ALSODetector,
    CalibratedDetector,
    DataSuiteDetector,
    FRaCDetector,
    GMMDetector,
    IsolationForestDetector,
    LOFDetector,
    LongRulesDetector,
)
from _detection import (
    CORRUPTIONS,
    ERROR_TYPES,
    TARGET_FRR,
    attribution_metrics,
    corrupt,
    detection_metrics,
    hif_outputs,
    split_real,
)
from _exp_utils import N_SEEDS, full_cohort, generate
from tabular_polygraph.fidelity.hif.auditor import HIFAuditor
from tabular_polygraph.fidelity.hif.orchestrator import build_hif_config


def baselines(dataset: str, seed: int) -> dict[str, object]:
    return {
        "IsolationForest": IsolationForestDetector(seed=seed),
        "LOF": LOFDetector(),
        "GMM": GMMDetector(seed=seed),
        "FRaC": FRaCDetector(seed=seed),
        "ALSO": ALSODetector(seed=seed),
        "Data-SUITE (uncertainty)": DataSuiteDetector("uncertainty", seed=seed),
        "Data-SUITE (inconsistency)": DataSuiteDetector("inconsistency", seed=seed),
        "Long et al. rules": LongRulesDetector.for_dataset(dataset),
    }


class Methods:
    """HIF and the baselines, fitted once per seed on the shared split."""

    def __init__(
        self, dataset: str, model: pd.DataFrame, cal: pd.DataFrame, seed: int
    ) -> None:
        self.hif = HIFAuditor(
            build_hif_config(random_state=seed, target_frr=TARGET_FRR)
        ).fit(model, calibration_data=cal)
        self.detectors = {
            name: CalibratedDetector(det).fit(model, cal)
            for name, det in baselines(dataset, seed).items()
        }

    def names(self) -> list[str]:
        return ["HIF", *self.detectors]

    def run(self, rows: pd.DataFrame) -> dict[str, dict]:
        """flags, scores (higher = more anomalous) and blamed column per row."""
        out = {}
        out["HIF"] = hif_outputs(self.hif.score(rows))
        for name, det in self.detectors.items():
            attribution = det.detector.attribute(rows)
            out[name] = {
                "flags": det.flags(rows, TARGET_FRR),
                "scores": det.detector.score(rows),
                "blamed": None
                if attribution is None
                else attribution.idxmax(axis=1).to_numpy(dtype=object),
            }
        return out


def run_seed(dataset: str, n_rows: int, seed: int, levels: list[float]):
    real = full_cohort(dataset, n_rows, seed)
    model, cal, evaluation = split_real(real, seed)
    synthetic = generate(model, len(evaluation), seed, "gaussian_copula")
    synthetic = synthetic[model.columns].reset_index(drop=True)
    methods = Methods(dataset, model, cal, seed)

    # Measured false-rejection rate on the untouched genuine evaluation rows.
    genuine = []
    clean = methods.run(evaluation)
    for name in methods.names():
        flags = clean[name]["flags"]
        row = {
            "seed": seed,
            "method": name,
            "frr": float(flags.mean()),
            "n": len(flags),
        }
        if name == "HIF":
            layers = pd.Series(clean[name]["layer"][flags]).value_counts()
            row.update({f"hif_flags_{k}": int(v) for k, v in layers.items()})
        genuine.append(row)

    results = []
    cohorts = {"real": (evaluation, ERROR_TYPES), "synthetic": (synthetic, CORRUPTIONS)}
    for cohort, (rows, strategies) in cohorts.items():
        for strategy in strategies:
            kind = "error" if strategy in ERROR_TYPES else "control"
            for level in levels:
                corrupted, changed = corrupt(
                    strategy, rows, model, evaluation, level, seed, cohort
                )
                marked = changed.any(axis=1).to_numpy()
                outputs = methods.run(corrupted)
                for name, o in outputs.items():
                    results.append(
                        {
                            "seed": seed,
                            "cohort": cohort,
                            "kind": kind,
                            "corruption": strategy,
                            "level": level,
                            "method": name,
                            **detection_metrics(marked, o["flags"], o["scores"], kind),
                            **(
                                attribution_metrics(changed, o["flags"], o["blamed"])
                                if kind == "error" and strategy != "marginal_resampling"
                                else {}
                            ),
                        }
                    )
                print(
                    f"  seed {seed} {cohort}/{strategy} level={level} done", flush=True
                )
    return results, genuine


def summarize(df: pd.DataFrame) -> pd.DataFrame:
    metrics = [
        c
        for c in (
            "precision",
            "recall",
            "f1",
            "roc_auc",
            "pr_auc",
            "flag_rate_marked",
            "flag_rate_unmarked",
            "attribution_accuracy",
            "attribution_random",
        )
        if c in df.columns
    ]
    keys = ["cohort", "kind", "corruption", "level", "method"]
    grouped = df.groupby(keys, sort=False)[metrics]
    mean = grouped.mean().add_suffix("_mean")
    sem = grouped.sem().add_suffix("_sem")
    return pd.concat([mean, sem], axis=1).round(4).reset_index()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[1])
    parser.add_argument("--dataset", default="census_acs")
    parser.add_argument("--rows", type=int, default=2000)
    parser.add_argument("--seeds", type=int, default=N_SEEDS)
    parser.add_argument("--corruption-levels", default="0.1,0.4")
    parser.add_argument("--output-dir", default="outputs")
    args = parser.parse_args()

    levels = [float(x) for x in args.corruption_levels.split(",") if x.strip()]
    results, genuine = [], []
    for seed in range(42, 42 + args.seeds):
        r, g = run_seed(args.dataset, args.rows, seed, levels)
        results += r
        genuine += g

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    stem = f"detection_{args.dataset}"
    raw = pd.DataFrame(results)
    raw.to_csv(out_dir / f"{stem}_raw.csv", index=False)
    summarize(raw).to_csv(out_dir / f"{stem}_summary.csv", index=False)
    frr = pd.DataFrame(genuine)
    frr.to_csv(out_dir / f"{stem}_genuine_frr.csv", index=False)
    print(frr.groupby("method")["frr"].agg(["mean", "sem"]).round(3).to_string())
    print(f"\nResults saved to {out_dir}/{stem}_*.csv")


if __name__ == "__main__":
    main()
