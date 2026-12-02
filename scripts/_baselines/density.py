"""Density and isolation baselines on the encoded row (Section 4.5).

Isolation Forest, LOF and a Gaussian mixture score each row from the joint
encoding (standardised numerics, one-hot categoricals); none attributes a
score to a column.  Thresholds come from ``CalibratedDetector``.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest
from sklearn.mixture import GaussianMixture
from sklearn.neighbors import LocalOutlierFactor

from .base import Detector, TabularEncoder


class IsolationForestDetector(Detector):
    name = "IF"

    def __init__(self, seed: int = 0) -> None:
        self.seed = seed

    def fit(self, real: pd.DataFrame) -> IsolationForestDetector:
        self.encoder = TabularEncoder().fit(real)
        self.model = IsolationForest(random_state=self.seed, n_jobs=-1).fit(
            self.encoder.transform(real)
        )
        return self

    def score(self, rows: pd.DataFrame) -> np.ndarray:
        return -self.model.score_samples(self.encoder.transform(rows))


class LOFDetector(Detector):
    name = "LOF"

    def __init__(self, n_neighbors: int = 20) -> None:
        self.n_neighbors = n_neighbors

    def fit(self, real: pd.DataFrame) -> LOFDetector:
        self.encoder = TabularEncoder().fit(real)
        self.model = LocalOutlierFactor(n_neighbors=self.n_neighbors, novelty=True).fit(
            self.encoder.transform(real)
        )
        return self

    def score(self, rows: pd.DataFrame) -> np.ndarray:
        return -self.model.score_samples(self.encoder.transform(rows))


class GMMDetector(Detector):
    """Negative log-likelihood under a Gaussian mixture.

    The component count is chosen by BIC over ``components`` (default 1-6);
    ``reg_covar`` guards against singular covariances on one-hot columns.
    """

    name = "GMM"

    def __init__(self, seed: int = 0, components: range = range(1, 7)) -> None:
        self.seed = seed
        self.components = components

    def fit(self, real: pd.DataFrame) -> GMMDetector:
        self.encoder = TabularEncoder().fit(real)
        X = self.encoder.transform(real)
        fits = [
            GaussianMixture(
                n_components=k,
                covariance_type="full",
                random_state=self.seed,
                reg_covar=1e-4,
                max_iter=300,
            ).fit(X)
            for k in self.components
        ]
        self.model = min(fits, key=lambda m: m.bic(X))
        return self

    def score(self, rows: pd.DataFrame) -> np.ndarray:
        return -self.model.score_samples(self.encoder.transform(rows))
