"""
tabular_polygraph.fidelity.hif.calibration
------------------------------------------
Conformal calibration and layer aggregation for HIF.

Each HIF layer emits a raw anomaly score per row (higher = less consistent
with the reference data).  Scores are converted to conformal p-values
against held-out real ("calibration") rows, so every layer is on a common
scale, and the per-layer p-values ("validities") are aggregated.

The flag threshold follows split-conformal outlier testing (Vovk et al.;
Bates et al., 2023).  Calibration rows get leave-one-out p-values, i.e. each
is compared with the *other* calibration rows only, and a new row is flagged
when its aggregated validity is strictly below the k-th smallest calibration
validity, k = floor(alpha * (n + 1)).  If the new row and the calibration
rows are exchangeable (both genuine real data), the probability of flagging
it is at most alpha.  Leave-one-out p-values ignore the new row, which makes
the calibration validities slightly smaller than in the fully symmetric
construction; the test is therefore conservative, never anti-conservative.
"""

from __future__ import annotations

import math
import warnings

import numpy as np

from tabular_polygraph._config import HIF_AGGREGATIONS

__all__ = [
    "conformal_pvalues",
    "calibration_pvalues",
    "aggregate_validities",
    "frr_threshold",
    "flags_at_frr",
    "robust_exceedance",
    "weakest_layer",
]

_EPS = 1e-9  # guards floor(alpha * (n + 1)) against floating-point error


def conformal_pvalues(calibration_scores: np.ndarray, scores: np.ndarray) -> np.ndarray:
    """Conformal p-values of new rows: ``(1 + #{cal >= s}) / (n_cal + 1)``.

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


def calibration_pvalues(calibration_scores: np.ndarray) -> np.ndarray:
    """Leave-one-out p-values of the calibration rows themselves.

    Row i is compared with the other calibration rows only:
    ``(1 + #{j != i : s_j >= s_i}) / (n + 1)``.  Comparing a row with a set
    that contains itself would count it twice and inflate its validity.
    """
    s = np.asarray(calibration_scores, dtype=float)
    n = len(s)
    if n == 0:
        return np.ones(0)
    # #{j : s_j >= s_i} counts row i itself, so it equals 1 + #{j != i : ...}.
    # Integer counts keep these p-values bit-identical to conformal_pvalues'
    # for an equal score (a float subtraction could differ by one ulp).
    n_ge = n - np.searchsorted(np.sort(s), s, side="left")
    return n_ge / (n + 1.0)


def aggregate_validities(validities: list[np.ndarray], method: str) -> np.ndarray:
    """Combine per-layer validities in (0, 1] (higher = more consistent).

    ``geometric``/``arithmetic``/``harmonic`` are the corresponding means,
    ``product`` multiplies the layers and ``min`` keeps the weakest layer.
    ``vote`` is majority voting: a strict majority of the k layers rejects at
    level a exactly when the m-th smallest layer p-value is below a, with
    m = floor(k/2) + 1, so the vote statistic is that order statistic (the
    median for 3 layers, the maximum for 2) and is calibrated like the rest.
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
    m = v.shape[0] // 2 + 1  # vote: strict-majority order statistic
    return np.sort(v, axis=0)[m - 1]


def frr_threshold(calibration_validity: np.ndarray, target_frr: float) -> float:
    """Conformal validity cut-off for a target false-rejection rate alpha.

    Returns the k-th smallest calibration validity, k = floor(alpha (n + 1));
    rows with validity strictly below it are flagged.  When k < 1 the
    calibration set is too small to reject anything at level alpha: the
    cut-off is -inf (nothing is flagged) and a warning is issued.
    """
    v = np.sort(np.asarray(calibration_validity, dtype=float))
    n = len(v)
    k = math.floor(target_frr * (n + 1) + _EPS)
    if k < 1:
        warnings.warn(
            f"{n} calibration rows cannot support target_frr={target_frr}: "
            f"at least {math.ceil(1 / target_frr) - 1} are needed; no rows "
            "will be flagged.",
            UserWarning,
            stacklevel=2,
        )
        return -math.inf
    return float(v[k - 1])


def flags_at_frr(result: dict, target_frr: float) -> np.ndarray:
    """Re-threshold a ``hif_score`` result at another target FRR.

    Uses the held-out calibration validities stored in the result, so no
    refitting is needed.
    """
    tau = frr_threshold(np.asarray(result["calibration_validity"]), target_frr)
    return np.asarray(result["row_validity"]) < tau


def robust_exceedance(calibration_scores: np.ndarray, scores: np.ndarray) -> np.ndarray:
    """How far scores lie above the calibration scores, in robust units.

    ``(s - median) / IQR`` of the calibration scores (falling back to the
    standard deviation, then 1, when the IQR is 0, e.g. a mostly-zero layer).
    Comparable across layers with different raw scales.
    """
    cal = np.asarray(calibration_scores, dtype=float)
    s = np.asarray(scores, dtype=float)
    if len(cal) == 0:
        return np.zeros(len(s))
    q25, q50, q75 = np.percentile(cal, [25, 50, 75])
    scale = q75 - q25
    if scale <= 0:
        scale = float(np.std(cal)) or 1.0
    return (s - q50) / scale


def weakest_layer(pvalues: np.ndarray, exceedance: np.ndarray) -> np.ndarray:
    """Index of the layer to blame per row (arrays of shape layers x rows).

    The layer with the smallest p-value; ties (e.g. several layers at the
    minimum 1 / (n + 1)) go to the layer whose score lies furthest beyond its
    calibration distribution, instead of always to the first layer.
    """
    p = np.asarray(pvalues, dtype=float)
    z = np.asarray(exceedance, dtype=float)
    tied = p == p.min(axis=0, keepdims=True)
    return np.where(tied, z, -np.inf).argmax(axis=0)
