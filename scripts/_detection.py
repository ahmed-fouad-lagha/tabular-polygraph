"""Shared protocol of the error-detection experiments (scripts 05, 06, 25).

Per seed the real sample is split into model, calibration and evaluation
rows; methods are fitted on the model rows and calibrated on the calibration
rows to ``TARGET_FRR``; corruptions are planted into the evaluation rows (or a
synthetic cohort), each (seed, cohort, corruption, level) cell on its own
random stream.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.metrics import (
    average_precision_score,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)

from _baselines import CalibratedDetector, comparators
from _corruptions import CONTROL_TYPES, ERROR_TYPES
from tabular_polygraph.fidelity.hif.auditor import HIFAuditor
from tabular_polygraph.fidelity.hif.calibration import flags_at_frr
from tabular_polygraph.fidelity.hif.orchestrator import build_hif_config

TARGET_FRR = 0.05
SPLIT = (0.6, 0.2, 0.2)  # model, calibration, evaluation
CORRUPTIONS = {**ERROR_TYPES, **CONTROL_TYPES}

# HIF variants of the ablations (06, 25): name -> (ablation_mode, aggregation).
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
AGGREGATOR_VARIANTS = [v for v, (mode, _) in VARIANTS.items() if mode == "full"]

__all__ = [
    "AGGREGATOR_VARIANTS",
    "CONTROL_TYPES",
    "CORRUPTIONS",
    "ERROR_TYPES",
    "Methods",
    "SPLIT",
    "TARGET_FRR",
    "VARIANTS",
    "attribution_metrics",
    "corrupt",
    "detection_metrics",
    "detection_rows",
    "hif_outputs",
    "split_real",
    "variant_auditor",
]


def split_real(
    real: pd.DataFrame, seed: int
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """(model, calibration, evaluation) rows, disjoint."""
    order = np.random.default_rng([seed, 1]).permutation(len(real))
    n_model = int(round(SPLIT[0] * len(real)))
    n_cal = int(round(SPLIT[1] * len(real)))
    parts = np.split(order, [n_model, n_model + n_cal])
    return tuple(real.iloc[p].reset_index(drop=True) for p in parts)  # type: ignore[return-value]


def hif_outputs(result: dict, target_frr: float = TARGET_FRR) -> dict:
    """Flags at ``target_frr``, scores (higher = more anomalous), blamed column
    and layer per row from an ``HIFAuditor.score`` result.

    HIF names a column only for rows it flags at its own ``target_frr``, so
    the result must have been calibrated at the same rate.
    """
    if not np.isclose(result["target_frr"], target_frr):
        raise ValueError(
            f"result calibrated at target_frr={result['target_frr']}, asked for "
            f"{target_frr}: flags and blamed columns would disagree"
        )
    return {
        "flags": flags_at_frr(result, target_frr),
        "scores": 1.0 - np.asarray(result["row_validity"], dtype=float),
        "blamed": np.asarray(result["row_attribution"], dtype=object),
        "layer": np.asarray(result["row_attribution_layer"], dtype=object),
    }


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


def variant_auditor(variant: str, seed: int) -> HIFAuditor:
    """Unfitted HIF auditor of one of ``VARIANTS``, calibrated to ``TARGET_FRR``."""
    mode, aggregation = VARIANTS[variant]
    return HIFAuditor(
        build_hif_config(
            random_state=seed,
            target_frr=TARGET_FRR,
            ablation_mode=mode,
            aggregation=aggregation,
        )
    )


def detection_rows(
    hif: HIFAuditor,
    model: pd.DataFrame,
    evaluation: pd.DataFrame,
    seed: int,
    levels: list[float],
) -> list[dict]:
    """A fitted, calibrated HIF auditor on the evaluation rows: its measured
    false-rejection rate on them untouched, and detection (and attribution)
    of every error type planted at every level."""
    genuine_frr = float(hif_outputs(hif.score(evaluation))["flags"].mean())
    rows = []
    for strategy in ERROR_TYPES:
        for level in levels:
            corrupted, changed = corrupt(
                strategy, evaluation, model, evaluation, level, seed, "real"
            )
            out = hif_outputs(hif.score(corrupted))
            marked = changed.any(axis=1).to_numpy()
            rows.append(
                {
                    "corruption": strategy,
                    "level": level,
                    "genuine_frr": genuine_frr,
                    **detection_metrics(marked, out["flags"], out["scores"], "error"),
                    **(
                        attribution_metrics(changed, out["flags"], out["blamed"])
                        if strategy != "marginal_resampling"
                        else {}
                    ),
                }
            )
    return rows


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
            for name, det in comparators(dataset, seed).items()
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
