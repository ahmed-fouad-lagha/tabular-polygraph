"""
Experiment: planted errors and negative controls, every detector at the same
false-rejection rate.

Per seed the real sample is split into model rows (60%), calibration rows
(20%) and evaluation rows (20%).  HIF and every baseline (``_baselines``:
Isolation Forest, LOF, Gaussian mixture, FRaC, Data-SUITE, the rule checks of
Long et al.) are fitted on the model rows and calibrated on the same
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

import numpy as np
import pandas as pd
from sklearn.metrics import (
    average_precision_score,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))

# ruff: noqa: E402
from _baselines import (
    CalibratedDetector,
    DataSuiteDetector,
    FRaCDetector,
    GMMDetector,
    IsolationForestDetector,
    LOFDetector,
    LongRulesDetector,
)
from _corruptions import CONTROL_TYPES, ERROR_TYPES
from _exp_utils import N_SEEDS, full_cohort, generate
from tabular_polygraph.fidelity.hif.auditor import HIFAuditor
from tabular_polygraph.fidelity.hif.calibration import flags_at_frr
from tabular_polygraph.fidelity.hif.orchestrator import build_hif_config

TARGET_FRR = 0.05
SPLIT = (0.6, 0.2, 0.2)  # model, calibration, evaluation
CORRUPTIONS = {**ERROR_TYPES, **CONTROL_TYPES}


def split_real(
    real: pd.DataFrame, seed: int
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """(model, calibration, evaluation) rows, disjoint."""
    order = np.random.default_rng([seed, 1]).permutation(len(real))
    n_model = int(round(SPLIT[0] * len(real)))
    n_cal = int(round(SPLIT[1] * len(real)))
    parts = np.split(order, [n_model, n_model + n_cal])
    return tuple(real.iloc[p].reset_index(drop=True) for p in parts)  # type: ignore[return-value]


def baselines(dataset: str, seed: int) -> dict[str, object]:
    return {
        "IsolationForest": IsolationForestDetector(seed=seed),
        "LOF": LOFDetector(),
        "GMM": GMMDetector(seed=seed),
        "FRaC": FRaCDetector(seed=seed),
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
        result = self.hif.score(rows)
        out["HIF"] = {
            "flags": flags_at_frr(result, TARGET_FRR),
            "scores": 1.0 - np.asarray(result["row_validity"], dtype=float),
            "blamed": np.asarray(result["row_attribution"], dtype=object),
            "layer": np.asarray(result["row_attribution_layer"], dtype=object),
        }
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


def detection_metrics(
    marked: np.ndarray, flags: np.ndarray, scores: np.ndarray, kind: str
) -> dict:
    out = {
        "n_marked": int(marked.sum()),
        "n_flagged": int(flags.sum()),
        "flag_rate_marked": float(flags[marked].mean()) if marked.any() else np.nan,
        "flag_rate_unmarked": float(flags[~marked].mean())
        if (~marked).any()
        else np.nan,
    }
    both = marked.any() and (~marked).any()
    if kind == "error" and both:
        out.update(
            precision=precision_score(marked, flags, zero_division=0.0),
            recall=recall_score(marked, flags, zero_division=0.0),
            f1=f1_score(marked, flags, zero_division=0.0),
            roc_auc=float(roc_auc_score(marked, scores)),
            pr_auc=float(average_precision_score(marked, scores)),
        )
    else:
        out.update(
            precision=np.nan, recall=np.nan, f1=np.nan, roc_auc=np.nan, pr_auc=np.nan
        )
    return out


def attribution_metrics(
    changed: pd.DataFrame, flags: np.ndarray, blamed: np.ndarray | None
) -> dict:
    """Share of flagged corrupted rows whose blamed column was changed, and
    the share a uniformly random column would reach on the same rows."""
    marked = changed.any(axis=1).to_numpy()
    rows = np.flatnonzero(marked & flags)
    if blamed is None or not len(rows):
        return {
            "attribution_accuracy": np.nan,
            "attribution_random": np.nan,
            "n_attributed": 0,
        }
    cols = list(changed.columns)
    hits = [
        blamed[r] in cols and bool(changed.iat[r, cols.index(blamed[r])]) for r in rows
    ]
    return {
        "attribution_accuracy": float(np.mean(hits)),
        "attribution_random": float(changed.iloc[rows].mean(axis=1).mean()),
        "n_attributed": len(rows),
    }


def corrupt(
    strategy: str,
    rows: pd.DataFrame,
    reference: pd.DataFrame,
    pool: pd.DataFrame,
    level: float,
    seed: int,
    cohort: str,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """One cell's corrupted cohort and changed cells, on its own random stream.

    Values are drawn from the model rows; ``real_shifted`` draws genuine rows
    from ``pool`` (the evaluation rows, which no method saw).
    """
    rng = np.random.default_rng(
        [
            seed,
            ["real", "synthetic"].index(cohort),
            list(CORRUPTIONS).index(strategy),
            round(level * 1000),
        ]
    )
    source = pool if strategy == "real_shifted" else reference
    return CORRUPTIONS[strategy](rows, source, level, rng)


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
