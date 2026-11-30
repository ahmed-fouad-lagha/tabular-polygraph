"""
tabular_polygraph.fidelity.hif.calibration
------------------------------------------
Conformal calibration and layer aggregation for HIF.

Each HIF layer emits a raw anomaly score (higher = less consistent with the
reference data).  Scores are converted to conformal p-values against held-out
real rows, so that every layer is uniform on genuine data and therefore on a
common scale.  Per-layer p-values ("validities") are then combined by one of
several aggregators.
"""

from __future__ import annotations

import numpy as np

from tabular_polygraph._config import HIF_AGGREGATIONS

__all__ = [
    "conformal_pvalues",
    "aggregate_validities",
    "frr_threshold",
    "flags_at_frr",
]


def conformal_pvalues(calibration_scores: np.ndarray, scores: np.ndarray) -> np.ndarray:
    """Conformal p-values ``(1 + #{cal >= s}) / (n_cal + 1)``.

    Higher raw scores are more anomalous.  A score no larger than every
    calibration score gets p = 1; one larger than all of them gets
    ``1 / (n_cal + 1)``.  With no calibration scores every p-value is 1.
    """
    cal = np.sort(np.asarray(calibration_scores, dtype=float))
    n = len(cal)
    if n == 0:
        return np.ones(len(scores))
    n_ge = n - np.searchsorted(cal, np.asarray(scores, dtype=float), side="left")
    return (1.0 + n_ge) / (n + 1.0)


def aggregate_validities(
    validities: list[np.ndarray], method: str, vote_alpha: float = 0.05
) -> np.ndarray:
    """Combine per-layer validities in (0, 1] (higher = more consistent).

    ``geometric``/``arithmetic``/``harmonic`` are the corresponding means,
    ``product`` multiplies the layers, ``min`` keeps the weakest layer and
    ``vote`` returns the fraction of layers whose validity is at least
    ``vote_alpha`` (a row is rejected when a majority of layers fail).
    """
    if not validities:
        raise ValueError("aggregate_validities needs at least one layer")
    if method not in HIF_AGGREGATIONS:
        raise ValueError(f"Unknown aggregation {method!r}; expected {HIF_AGGREGATIONS}")
    v = np.vstack(validities)
    if method == "geometric":
        return np.exp(np.log(v).mean(axis=0))
    if method == "arithmetic":
        return v.mean(axis=0)
    if method == "harmonic":
        return v.shape[0] / (1.0 / v).sum(axis=0)
    if method == "product":
        return np.exp(np.log(v).sum(axis=0))
    if method == "min":
        return v.min(axis=0)
    return (v >= vote_alpha).mean(axis=0)  # vote


def frr_threshold(calibration_validity: np.ndarray, method: str, target_frr: float):
    """Validity cut-off rejecting about ``target_frr`` of held-out real rows.

    Rows with validity strictly below the cut-off are flagged.  For ``vote``
    the cut-off is the majority rule (0.5).  Ties at the quantile make the
    realised rate at most ``target_frr`` on the calibration rows.
    """
    if method == "vote":
        return 0.5
    if len(calibration_validity) == 0:
        return 0.0
    return float(np.quantile(calibration_validity, target_frr))


def flags_at_frr(result: dict, target_frr: float) -> np.ndarray:
    """Re-threshold a conformal ``hif_score`` result at another target FRR.

    Uses the held-out calibration validities stored in the result, so no
    refitting is needed.
    """
    tau = frr_threshold(
        np.asarray(result["calibration_validity"]), result["aggregation"], target_frr
    )
    return np.asarray(result["row_validity"]) < tau
