"""Detector interface and the calibration every detector shares.

A detector is fitted on real rows and scores any rows: a higher score means
more anomalous.  Detectors that explain a score by column also implement
``attribute``.  Thresholds are never a detector's own business:
``CalibratedDetector`` fits a detector on the model rows, scores held-out real
calibration rows and flags new rows by split-conformal p-values, with exactly
the functions HIF uses (``tabular_polygraph.fidelity.hif.calibration``).  Given
the same calibration rows, every detector and HIF therefore flag at the same
false-rejection rate on genuine data.
"""

from __future__ import annotations

from abc import ABC, abstractmethod

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, clone
from sklearn.model_selection import GridSearchCV, KFold
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from tabular_polygraph.fidelity.hif.calibration import (
    calibration_pvalues,
    conformal_pvalues,
    frr_threshold,
)


def is_categorical(col: pd.Series) -> bool:
    """Non-numeric and boolean columns are categorical (as in HIF)."""
    return not pd.api.types.is_numeric_dtype(col) or pd.api.types.is_bool_dtype(col)


class Detector(ABC):
    """Row-level anomaly detector fitted on real rows."""

    name: str

    @abstractmethod
    def fit(self, real: pd.DataFrame) -> Detector:
        """Learn from genuine rows."""

    @abstractmethod
    def score(self, rows: pd.DataFrame) -> np.ndarray:
        """Anomaly score per row; higher is more anomalous."""

    def attribute(self, rows: pd.DataFrame) -> pd.DataFrame | None:
        """Per-column contribution to the score (rows x columns), if defined."""
        return None


class CalibratedDetector:
    """A detector with a split-conformal flag threshold.

    ``fit(model_rows, calibration_rows)`` fits the detector on the model rows
    only and stores the scores of the held-out real calibration rows.  A new
    row's p-value is ``(1 + #{calibration scores >= s}) / (n_cal + 1)``; rows
    are flagged when it falls below the cut-off ``frr_threshold`` gives for the
    target false-rejection rate.
    """

    def __init__(self, detector: Detector) -> None:
        self.detector = detector
        self.calibration_scores: np.ndarray | None = None

    @property
    def name(self) -> str:
        return self.detector.name

    def fit(
        self, model_rows: pd.DataFrame, calibration_rows: pd.DataFrame
    ) -> CalibratedDetector:
        self.detector.fit(model_rows)
        self.calibration_scores = np.asarray(
            self.detector.score(calibration_rows), dtype=float
        )
        return self

    def _calibration(self) -> np.ndarray:
        if self.calibration_scores is None:
            raise RuntimeError(f"{self.name} has not been calibrated; call fit()")
        return self.calibration_scores

    def pvalues(self, rows: pd.DataFrame) -> np.ndarray:
        return conformal_pvalues(self._calibration(), self.detector.score(rows))

    def flags(self, rows: pd.DataFrame, target_frr: float) -> np.ndarray:
        cutoff = frr_threshold(calibration_pvalues(self._calibration()), target_frr)
        return self.pvalues(rows) < cutoff


class TabularEncoder:
    """Standardised numeric columns and one-hot categorical columns.

    Fitted on real rows only.  Missing numeric values take the training
    median; categories unseen in training encode as all zeros.
    """

    def fit(self, real: pd.DataFrame) -> TabularEncoder:
        self.categorical = [c for c in real.columns if is_categorical(real[c])]
        self.numeric = [c for c in real.columns if c not in self.categorical]
        self.medians = real[self.numeric].median()
        self.scaler = (
            StandardScaler().fit(real[self.numeric].fillna(self.medians))
            if self.numeric
            else None
        )
        self.onehot = (
            OneHotEncoder(handle_unknown="ignore", sparse_output=False).fit(
                real[self.categorical].astype(str)
            )
            if self.categorical
            else None
        )
        return self

    def transform(self, rows: pd.DataFrame) -> np.ndarray:
        parts = []
        if self.scaler is not None:
            parts.append(self.scaler.transform(rows[self.numeric].fillna(self.medians)))
        if self.onehot is not None:
            parts.append(self.onehot.transform(rows[self.categorical].astype(str)))
        if not parts:
            raise ValueError("no columns to encode")
        return np.hstack(parts)


class PrunedTree(BaseEstimator):
    """A tree whose cost-complexity pruning strength is chosen by 3-fold CV.

    Stands in for WEKA's reduced-error-pruned trees (J48, REPTree, M5'),
    which scikit-learn does not provide.
    """

    def __init__(
        self, tree=None, seed: int = 0, max_candidates: int = 20, scoring=None
    ) -> None:
        self.tree = tree
        self.seed = seed
        self.max_candidates = max_candidates
        self.scoring = scoring  # GridSearchCV scoring; None: the tree's own score

    def fit(self, X, y):
        tree = clone(self.tree)
        alphas = tree.cost_complexity_pruning_path(X, y).ccp_alphas[:-1]
        alphas = np.unique(np.maximum(alphas, 0.0))
        if len(alphas) > self.max_candidates:
            alphas = np.quantile(alphas, np.linspace(0, 1, self.max_candidates))
        cv = KFold(3, shuffle=True, random_state=self.seed)
        if len(alphas) > 1 and len(y) >= 6:
            search = GridSearchCV(
                tree, {"ccp_alpha": alphas}, cv=cv, scoring=self.scoring
            )
            self.model_ = search.fit(X, y).best_estimator_
        else:
            self.model_ = tree.fit(X, y)
        return self

    @property
    def classes_(self):
        return self.model_.classes_

    def predict(self, X):
        return self.model_.predict(X)

    def predict_proba(self, X):
        return self.model_.predict_proba(X)
