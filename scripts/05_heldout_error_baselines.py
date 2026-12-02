"""
Experiment: planted errors and negative controls vs outlier baselines.

For each seed the real sample is split: the generator and every detector (HIF,
Isolation Forest, LOF, GMM) are fitted on 80%; the other 20% is a holdout of
real rows none of them saw.  Corruptions are planted into the clean synthetic
cohort (see ``_corruptions.py``):

* error types (marginal_resampling, conditional_swap, imputation_artifact):
  detection is scored with F1, precision, recall, ROC-AUC and PR-AUC;
* negative controls (near_duplicate, real_shifted): marked rows are valid
  (real_shifted rows are genuine holdout records), so the flag rate on them is
  reported; it should not exceed the flag rate of genuine data.

Run:
    python scripts/05_heldout_error_baselines.py --dataset census_acs --rows 2000 \
      --corruption-levels 0.4
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import sem
from sklearn.ensemble import IsolationForest
from sklearn.metrics import (
    average_precision_score,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.mixture import GaussianMixture
from sklearn.neighbors import LocalOutlierFactor
from sklearn.preprocessing import OneHotEncoder, StandardScaler

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))

# ruff: noqa: E402
from _corruptions import CONTROL_TYPES, ERROR_TYPES
from _exp_utils import N_SEEDS, audit_hif, full_cohort, generate


def _encode_for_outlier_detection(
    real: pd.DataFrame, syn: pd.DataFrame
) -> tuple[np.ndarray, np.ndarray]:
    cat_cols = [c for c in real.columns if not pd.api.types.is_numeric_dtype(real[c])]
    num_cols_list = [c for c in real.columns if pd.api.types.is_numeric_dtype(real[c])]
    parts_real, parts_syn = [], []
    if num_cols_list:
        scaler = StandardScaler()
        parts_real.append(scaler.fit_transform(real[num_cols_list].fillna(0)))
        parts_syn.append(scaler.transform(syn[num_cols_list].fillna(0)))
    if cat_cols:
        enc = OneHotEncoder(handle_unknown="ignore", sparse_output=False)
        parts_real.append(enc.fit_transform(real[cat_cols].astype(str)))
        parts_syn.append(enc.transform(syn[cat_cols].astype(str)))
    X_real = np.hstack(parts_real) if parts_real else np.zeros((len(real), 1))
    X_syn = np.hstack(parts_syn) if parts_syn else np.zeros((len(syn), 1))
    return X_real, X_syn


def detect_isolation_forest(
    real: pd.DataFrame, syn: pd.DataFrame, contamination: float = 0.2
) -> tuple[np.ndarray, np.ndarray]:
    X_real, X_syn = _encode_for_outlier_detection(real, syn)
    clf = IsolationForest(contamination=contamination, random_state=42, n_jobs=-1)
    clf.fit(X_real)
    scores = -clf.score_samples(X_syn)
    preds = (clf.predict(X_syn) == -1).astype(int)
    return preds, scores


def detect_lof(
    real: pd.DataFrame, syn: pd.DataFrame, contamination: float = 0.2
) -> tuple[np.ndarray, np.ndarray]:
    X_real, X_syn = _encode_for_outlier_detection(real, syn)
    clf = LocalOutlierFactor(n_neighbors=20, contamination=contamination, novelty=True)
    clf.fit(X_real)
    scores = -clf.score_samples(X_syn)
    preds = (clf.predict(X_syn) == -1).astype(int)
    return preds, scores


def detect_hif(
    real: pd.DataFrame, syn: pd.DataFrame, seed: int = 42
) -> tuple[np.ndarray, np.ndarray]:
    """HIF flags at its calibrated operating point and continuous penalties."""
    result = audit_hif(real, syn, seed=seed)
    scores = np.asarray(result["row_penalties"])
    preds = np.asarray(result["row_flags"], dtype=bool).astype(int)
    return preds, scores


def fit_gmm(real: pd.DataFrame, seed: int = 42) -> GaussianMixture:
    """Fit a Gaussian Mixture density model on the encoded real data.

    Component count is selected by BIC over ``k in [1, 6]``; ``reg_covar``
    guards against singular covariance on sparse one-hot encodings.
    """
    X_real, _ = _encode_for_outlier_detection(real, real)
    best_bic, best = np.inf, None
    for k in range(1, 7):
        m = GaussianMixture(
            n_components=k,
            covariance_type="full",
            random_state=seed,
            reg_covar=1e-4,
            max_iter=300,
            n_init=1,
        )
        m.fit(X_real)
        bic = m.bic(X_real)
        if bic < best_bic:
            best_bic, best = bic, m
    assert best is not None
    return best


def detect_gmm(
    gmm: GaussianMixture,
    real: pd.DataFrame,
    syn: pd.DataFrame,
    contamination: float = 0.2,
) -> tuple[np.ndarray, np.ndarray]:
    """Learned-density baseline: score records by negative log-likelihood.

    A synthetic record inconsistent with the joint distribution learned from
    the real data receives low density, hence a high score. The F1 threshold is
    the ``(1 - contamination)`` quantile of the *real* data's scores, mirroring
    the oracle ``contamination`` calibration granted to IF and LOF.
    """
    X_real, X_syn = _encode_for_outlier_detection(real, syn)
    scores = -gmm.score_samples(X_syn)
    thr = np.quantile(-gmm.score_samples(X_real), 1.0 - contamination)
    preds = (scores >= thr).astype(int)
    return preds, scores


CORRUPTIONS = {**ERROR_TYPES, **CONTROL_TYPES}
HOLDOUT_FRACTION = 0.2


def seed_cohort(
    dataset_id: str, n_rows: int, seed: int
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """(real_fit, real_holdout, clean synthetic cohort) for one seed."""
    real = full_cohort(dataset_id, n_rows, seed)
    order = np.random.default_rng([seed, 1]).permutation(len(real))
    n_hold = int(round(HOLDOUT_FRACTION * len(real)))
    holdout = real.iloc[order[:n_hold]].reset_index(drop=True)
    fit = real.iloc[order[n_hold:]].reset_index(drop=True)
    syn = generate(fit, len(fit), seed, "gaussian_copula")
    return fit, holdout, syn[fit.columns.intersection(syn.columns).tolist()]


def corrupt(
    strategy: str,
    syn_clean: pd.DataFrame,
    real_fit: pd.DataFrame,
    real_holdout: pd.DataFrame,
    level: float,
    seed: int,
) -> tuple[pd.DataFrame, np.ndarray]:
    """Corrupted cohort and marked rows for one (seed, strategy, level) cell.

    Each cell has its own random stream derived from (seed, strategy, level),
    so a cell is reproducible whichever other cells run alongside it.
    ``real_shifted`` draws from the holdout; the others from the fit rows.
    """
    rng = np.random.default_rng(
        [seed, list(CORRUPTIONS).index(strategy), round(level * 1000)]
    )
    reference = real_holdout if strategy == "real_shifted" else real_fit
    return CORRUPTIONS[strategy](syn_clean, reference, level, rng)


def _scores(marked: np.ndarray, preds: np.ndarray, scores: np.ndarray, kind: str):
    out = {
        "n_flagged": int(preds.sum()),
        "n_marked": int(marked.sum()),
        "flag_rate_marked": float(preds[marked].mean()) if marked.any() else np.nan,
        "flag_rate_unmarked": float(preds[~marked].mean())
        if (~marked).any()
        else np.nan,
    }
    if kind == "error" and marked.any() and (~marked).any():
        out.update(
            f1=f1_score(marked, preds, zero_division=0.0),
            precision=precision_score(marked, preds, zero_division=0.0),
            recall=recall_score(marked, preds, zero_division=0.0),
            roc_auc=float(roc_auc_score(marked, scores)),
            pr_auc=float(average_precision_score(marked, scores)),
        )
    else:
        out.update(
            f1=np.nan, precision=np.nan, recall=np.nan, roc_auc=np.nan, pr_auc=np.nan
        )
    return out


def run_experiment(
    dataset_id: str,
    n_rows: int,
    n_seeds: int,
    corruption_levels: list[float],
    output_dir: Path,
):
    all_results = []
    for seed_i in range(n_seeds):
        seed = 42 + seed_i
        print(f"\n{'=' * 60}\nSeed {seed} ({seed_i + 1}/{n_seeds})\n{'=' * 60}")
        real, holdout, syn_clean = seed_cohort(dataset_id, n_rows, seed)
        gmm = fit_gmm(real, seed=seed)

        for strategy in CORRUPTIONS:
            kind = "error" if strategy in ERROR_TYPES else "control"
            for level in corruption_levels:
                print(f"  [{strategy}] level={level:.2f}, seed={seed}", flush=True)
                corrupted, marked = corrupt(
                    strategy, syn_clean, real, holdout, level, seed
                )
                # Detector errors propagate: a failure must not be recorded
                # as an all-zero prediction (F1 = 0).
                detections = {
                    "HIF": detect_hif(real, corrupted, seed=seed),
                    "IsolationForest": detect_isolation_forest(
                        real, corrupted, contamination=level
                    ),
                    "LOF": detect_lof(real, corrupted, contamination=level),
                    "GMM": detect_gmm(gmm, real, corrupted, contamination=level),
                }
                for method, (preds, scores) in detections.items():
                    all_results.append(
                        {
                            "seed": seed,
                            "kind": kind,
                            "error_type": strategy,
                            "corruption_level": level,
                            "method": method,
                            **_scores(marked, np.asarray(preds), scores, kind),
                            # BIC-selected component count of the per-seed GMM.
                            "gmm_n_components": (
                                int(gmm.n_components) if method == "GMM" else np.nan
                            ),
                        }
                    )

    output_dir.mkdir(parents=True, exist_ok=True)
    df = pd.DataFrame(all_results)
    df.to_csv(output_dir / "heldout_errors_raw.csv", index=False)

    summary = (
        df.groupby(["kind", "error_type", "corruption_level", "method"])
        .agg(
            f1_mean=("f1", "mean"),
            f1_sem=("f1", sem),
            precision_mean=("precision", "mean"),
            recall_mean=("recall", "mean"),
            roc_auc_mean=("roc_auc", "mean"),
            pr_auc_mean=("pr_auc", "mean"),
            flag_rate_marked_mean=("flag_rate_marked", "mean"),
            flag_rate_unmarked_mean=("flag_rate_unmarked", "mean"),
            gmm_n_components_mean=("gmm_n_components", "mean"),
        )
        .round(3)
        .reset_index()
    )
    summary.to_csv(output_dir / "heldout_errors_summary.csv", index=False)

    methods = ["HIF", "IsolationForest", "LOF", "GMM"]
    for level in corruption_levels:
        sub = summary[summary["corruption_level"] == level]
        print(f"\n### Level {level}: errors, F1 (ROC-AUC / PR-AUC)")
        print("| Error type | " + " | ".join(methods) + " |")
        for etype in ERROR_TYPES:
            cells = []
            for m in methods:
                d = sub[(sub["error_type"] == etype) & (sub["method"] == m)]
                cells.append(
                    f"{d['f1_mean'].iloc[0]:.3f} ({d['roc_auc_mean'].iloc[0]:.3f} / "
                    f"{d['pr_auc_mean'].iloc[0]:.3f})"
                    if len(d)
                    else "-"
                )
            print(f"| {etype} | " + " | ".join(cells) + " |")
        print(f"\n### Level {level}: negative controls, flag rate on valid rows")
        print("| Control | " + " | ".join(methods) + " |")
        for ctype in CONTROL_TYPES:
            cells = []
            for m in methods:
                d = sub[(sub["error_type"] == ctype) & (sub["method"] == m)]
                cells.append(
                    f"{d['flag_rate_marked_mean'].iloc[0]:.3f}" if len(d) else "-"
                )
            print(f"| {ctype} | " + " | ".join(cells) + " |")

    print(f"\nResults saved to {output_dir}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Held-out error type experiment")
    parser.add_argument("--dataset", default="census_acs")
    parser.add_argument("--rows", type=int, default=2000)
    parser.add_argument("--seeds", type=int, default=N_SEEDS)
    parser.add_argument("--corruption-levels", default="0.4")
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=None,
        help="output directory (default: outputs/heldout_<dataset>)",
    )
    args = parser.parse_args()

    levels = [float(x) for x in args.corruption_levels.split(",")]
    run_experiment(
        dataset_id=args.dataset,
        n_rows=args.rows,
        n_seeds=args.seeds,
        corruption_levels=levels,
        output_dir=(
            args.output_dir
            if args.output_dir is not None
            else PROJECT_ROOT / "outputs" / f"heldout_{args.dataset}"
        ),
    )
