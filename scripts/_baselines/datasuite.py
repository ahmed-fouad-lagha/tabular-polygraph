"""Data-SUITE (Seedat, Crabbé & van der Schaar, ICML 2022).

Ported from the official code (github.com/vanderschaarlab/Data-SUITE,
Apache-2.0) in the configuration of the authors' real-data
experiments (``notebooks/adult_pipeline.ipynb``).  The conformal step
reproduces the behaviour of the ``nonconformist`` 2.1.0 classes that code
uses (``IcpRegressor``, ``RegressorNc``, ``RegressorNormalizer``,
``AbsErrorErrFunc``); it is written out here, not copied.

Fitted on real rows X (encoded to d features: numeric values as they are,
categorical columns one-hot as in the paper's Appendix B.1):

1. Representer: ``StandardScaler`` then ``PCA`` with ceil(d / 2) components,
   both fitted on X.  No copula: the real-data experiments ran with
   ``data_augment=False``, so the feature models are trained on X itself.
2. For every feature j: rows are split 80 / 20 into proper-training and
   calibration rows; a ``DecisionTreeRegressor(min_samples_leaf=5)`` g_j
   predicts the raw x_j from the PCA codes; a 1-nearest-neighbour regressor
   fitted on the proper-training codes predicts log(|g_j - x_j| + 1e-5) from
   the in-sample residuals, giving sigma_j(x) = exp(prediction); calibration
   scores are |g_j(x) - x_j| / sigma_j(x), and q_j is the floor(a (n + 1))-th
   largest (a = 0.1, the significance level hard-coded in the code; the paper
   states 0.05).  The interval of a row is g_j(x) +- q_j sigma_j(x).
3. Per row and feature: the normalised width
   Delta_j(x) = 2 q_j sigma_j(x) / (max - min of x_j over the proper-training
   rows), and whether x_j lies outside the interval widened by 5% of its
   width on each side (the code's ``helpers.py`` rule), with inclusive
   bounds as in Definition 3.1 (the code compares strictly, so a 0/1 feature
   predicted exactly by a pure leaf, whose interval has zero width, counted
   as outside on every row).

Two scores, as the paper defines them:

* ``uncertainty`` (Definition 3.2, the ranking used in the code's real-data
  experiments): Delta(x) = mean_j Delta_j(x).  It does not depend on the row's
  own values, only on where its representation lands;
* ``inconsistency`` (Definition 3.1): the number of features outside their
  interval (the paper's nu times d), with Delta / (1 + Delta) breaking ties.

Choices that follow the paper rather than the notebooks: ceil(d / 2) PCA
components (Appendix B.1; the Adult notebook uses 8 for 12 features) and
one-hot encoded categories (the code label-encodes them as integers).  So a
column with K categories counts as K features in both scores, and an unseen
category (an all-zero one-hot row) usually falls inside every interval, so
``inconsistency`` barely registers it.

Adaptations, disclosed: all features are scored (the code's notebooks chose
"suspect" features with KS tests against the test set, which would make the
feature set depend on the rows being scored); missing numeric values take the
training median (the code does not handle them); scores feed our split-
conformal calibration instead of the code's fixed top-p% cut.

Known behaviour, reported rather than patched: where a tree leaf is pure the
in-sample residual is 0 and sigma = 1e-5, which inflates q_j; rows whose
nearest neighbour has a larger residual then get intervals many times wider
than the feature's range, so Delta_j can far exceed 1.

``attribute`` sums, per original column, its features' terms: Delta_j / d for
``uncertainty``; the outside indicator plus its share of the tie-break for
``inconsistency``.  Each sums to the row's score.
"""

from __future__ import annotations

import math

import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.neighbors import KNeighborsRegressor
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.tree import DecisionTreeRegressor

from .base import Detector, is_categorical

SCORES = ("uncertainty", "inconsistency")


def conformal_quantile(scores: np.ndarray, significance: float) -> float:
    """``AbsErrorErrFunc.apply_inverse``: the floor(a (n + 1))-th largest
    calibration score (index clamped to the sample)."""
    s = np.sort(np.asarray(scores, dtype=float))[::-1]
    index = int(np.floor(significance * (s.size + 1))) - 1
    return float(s[min(max(index, 0), s.size - 1)])


class _FeatureInterval:
    """Normalised split-conformal interval for one feature (``IcpRegressor``
    with ``RegressorNc(tree, AbsErrorErrFunc, RegressorNormalizer(1-NN))``)."""

    def __init__(self, seed: int, significance: float) -> None:
        self.seed, self.significance = seed, significance

    def fit(
        self, codes: np.ndarray, y: np.ndarray, proper: np.ndarray, cal: np.ndarray
    ):
        self.model = DecisionTreeRegressor(min_samples_leaf=5, random_state=self.seed)
        self.model.fit(codes[proper], y[proper])
        residual = np.abs(self.model.predict(codes[proper]) - y[proper]) + 1e-5
        self.normalizer = KNeighborsRegressor(n_neighbors=1).fit(
            codes[proper], np.log(residual)
        )
        cal_scores = np.abs(self.model.predict(codes[cal]) - y[cal]) / self._sigma(
            codes[cal]
        )
        self.q = conformal_quantile(cal_scores, self.significance)
        self.range = float(y[proper].max() - y[proper].min())
        return self

    def _sigma(self, codes: np.ndarray) -> np.ndarray:
        return np.exp(self.normalizer.predict(codes))

    def intervals(self, codes: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        centre = self.model.predict(codes)
        half = self.q * self._sigma(codes)
        return centre - half, centre + half


class DataSuiteDetector(Detector):
    """Data-SUITE uncertainty (Delta) or inconsistency (nu) score."""

    def __init__(
        self, score: str = "uncertainty", seed: int = 42, significance: float = 0.1
    ) -> None:
        if score not in SCORES:
            raise ValueError(f"score must be one of {SCORES}, got {score!r}")
        self.kind, self.seed, self.significance = score, seed, significance
        self.name = f"Data-SUITE ({score})"

    # encoding ----------------------------------------------------------------

    def _encode(self, rows: pd.DataFrame) -> np.ndarray:
        parts = []
        if self.numeric:
            parts.append(rows[self.numeric].fillna(self.medians).to_numpy(float))
        if self.categorical:
            parts.append(self.onehot.transform(rows[self.categorical].astype(str)))
        return np.hstack(parts)

    def fit(self, real: pd.DataFrame) -> DataSuiteDetector:
        real = real.reset_index(drop=True)
        self.columns = list(real.columns)
        self.categorical = [c for c in real.columns if is_categorical(real[c])]
        self.numeric = [c for c in real.columns if c not in self.categorical]
        self.medians = real[self.numeric].median()
        self.owner = list(self.numeric)  # original column of each feature
        if self.categorical:
            self.onehot = OneHotEncoder(handle_unknown="ignore", sparse_output=False)
            self.onehot.fit(real[self.categorical].astype(str))
            for col, cats in zip(
                self.categorical, self.onehot.categories_, strict=True
            ):
                self.owner += [col] * len(cats)
        X = self._encode(real)
        d = X.shape[1]
        self.scaler = StandardScaler().fit(X)
        self.pca = PCA(n_components=math.ceil(d / 2), random_state=self.seed)
        codes = self.pca.fit_transform(self.scaler.transform(X))

        order = np.random.default_rng(self.seed).permutation(len(X))
        n_proper = int(len(X) * 0.8)
        proper, cal = order[:n_proper], order[n_proper:]
        self.features = [
            _FeatureInterval(self.seed, self.significance).fit(
                codes, X[:, j], proper, cal
            )
            for j in range(d)
        ]
        return self

    # scoring -----------------------------------------------------------------

    def _terms(self, rows: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
        """(Delta_j, outside_j) per row and encoded feature."""
        X = self._encode(rows.reset_index(drop=True))
        codes = self.pca.transform(self.scaler.transform(X))
        delta = np.zeros(X.shape)
        outside = np.zeros(X.shape)
        for j, feature in enumerate(self.features):
            low, high = feature.intervals(codes)
            width = high - low
            if feature.range > 0:
                delta[:, j] = width / feature.range
            slack = 0.05 * width
            # Inclusive bounds: x_j in CI_j (Definition 3.1).  The code's
            # strict test marks an exactly predicted value as outside a
            # zero-width interval (pure tree leaves on 0/1 features).
            inside = (X[:, j] >= low - slack) & (X[:, j] <= high + slack)
            outside[:, j] = ~inside
        return delta, outside

    def _per_feature(self, rows: pd.DataFrame) -> np.ndarray:
        delta, outside = self._terms(rows)
        d = delta.shape[1]
        if self.kind == "uncertainty":
            return delta / d
        mean_delta = delta.mean(axis=1, keepdims=True)
        return outside + delta / (d * (1.0 + mean_delta))

    def score(self, rows: pd.DataFrame) -> np.ndarray:
        return self._per_feature(rows).sum(axis=1)

    def attribute(self, rows: pd.DataFrame) -> pd.DataFrame:
        terms = self._per_feature(rows)
        out = pd.DataFrame(0.0, index=range(len(rows)), columns=self.columns)
        for j, col in enumerate(self.owner):
            out[col] += terms[:, j]
        return out
