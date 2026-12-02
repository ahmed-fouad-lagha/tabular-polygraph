"""FRaC: feature regression and classification (Noto, Brodley & Slonim,
Data Mining and Knowledge Discovery 25:109-133, 2012).

Implemented from the paper.  Details the paper leaves unstated follow the
authors' released code (bcb.cs.tufts.edu/frac, the version used for the DMKD
experiments); that code is GPL and is not copied here, only its documented
behaviour is reproduced.

For every feature i and every learner p, a model predicts x_i from all other
features (``rho_i``, Eq. 1): a classifier when i is nominal, a regressor when
it is numeric.  10-fold cross-validation on the training rows gives
out-of-fold (observed, predicted) pairs, from which an error model is built:

* numeric i: a histogram of the errors x_i - prediction with
  ``3 * max(2, floor(sqrt n))`` bins over the error range padded by one range
  on each side, smoothed by a Gaussian kernel of one bin (each source bin's
  mass is spread with the kernel truncated to the histogram and renormalised);
  a test error's probability is the mass of its bin, floored at 1e-99;
* nominal i: a confusion matrix of (predicted, observed) counts with a
  pseudocount of 1 in every cell, each predicted value's row normalised.

The model refitted on all training rows predicts test rows.  The normalised
surprisal of a test row (Eq. 6) is

    NS(x) = sum_p sum_i [ -log2 P(x_i | E_{p,i}, C_{p,i}(rho_i(x))) - H(X_i) ]

where H(X_i) is the entropy of feature i in the training rows (nominal:
category frequencies with a pseudocount of 1 per category; numeric: the same
smoothed histogram, over the training range); missing test values contribute
0.  As in the paper's experiments, the learners are a linear-kernel SVM, an
RBF-kernel SVM (LIBSVM defaults: C = 1, gamma = 1 / #inputs, epsilon = 0.1)
and a pruned decision tree; per the authors' README, FRaC is run once per
learner and the scores are added.

Types (authors' code): numeric columns with at most two distinct values are
nominal; constant columns and nominal columns whose values are all distinct
(ID-like) are dropped.

Adaptations, all disclosed:

* predictors are standardised (numeric) and one-hot encoded (nominal), and
  numeric SVR targets are standardised; the authors' runs used raw values,
  which makes RBF kernels degenerate on columns such as capital-gain;
* pruning: WEKA's J48 / REPTree (reduced-error pruning, 3 folds) become
  scikit-learn trees (``min_samples_leaf=2``, WEKA's minimum) whose
  cost-complexity pruning strength is chosen by 3-fold cross-validation;
* types, ranges and categories come from the training rows only (the authors'
  code read them from training and test rows together, which makes a row's
  score depend on the batch it is scored with);
* an observed category the training rows never show has probability 0; its
  surprisal is floored at -log2(1e-99) like the numeric error model's, rather
  than infinite, so the remaining features still rank such rows.

``attribute`` returns sum_p NS_{p,i}(x) per feature, an exact additive
decomposition of the score.  A corrupted column j also raises the surprisal of
every column whose model uses j, so attribution is "surprisal of column i given
the others", not necessarily the corrupted column.
"""

from __future__ import annotations

import math

import numpy as np
import pandas as pd
from scipy.special import ndtr
from sklearn.base import BaseEstimator, clone
from sklearn.compose import ColumnTransformer, TransformedTargetRegressor
from sklearn.impute import SimpleImputer
from sklearn.model_selection import GridSearchCV, KFold
from sklearn.pipeline import Pipeline, make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.svm import SVC, SVR
from sklearn.tree import DecisionTreeClassifier, DecisionTreeRegressor

from .base import Detector, is_categorical

EPSILON = 1e-99  # probability floor of the error models
LEARNERS = ("svm_linear", "svm_rbf", "tree")


# --- error models ------------------------------------------------------------


def smooth(mass: np.ndarray, sigma: float = 1.0) -> np.ndarray:
    """Spread each bin's mass with a Gaussian kernel centred on the bin.

    The kernel of source bin i (centre i + 0.5, ``sigma`` bins) is truncated
    to the histogram and renormalised, so total mass is preserved.
    """
    n = len(mass)
    edges = np.arange(n + 1)
    centres = np.arange(n) + 0.5
    cdf = ndtr((edges[None, :] - centres[:, None]) / sigma)  # (source, edge)
    kernel = np.diff(cdf, axis=1) / (cdf[:, -1] - cdf[:, 0])[:, None]
    return mass @ kernel


class SmoothedHistogram:
    """Smoothed histogram over ``[low, high]`` padded by one range per side."""

    def __init__(self, sample: np.ndarray, low: float, high: float) -> None:
        sample = np.asarray(sample, dtype=float)
        self.bins = 3 * max(2, math.isqrt(len(sample)))
        span = high - low
        self.low, self.high = low - span - 0.001, high + span + 0.001
        counts = np.bincount(self._bin(sample), minlength=self.bins)
        self.mass = smooth(counts / len(sample))

    def _bin(self, x: np.ndarray) -> np.ndarray:
        return np.floor(self.bins * (x - self.low) / (self.high - self.low)).astype(int)

    def __call__(self, x: np.ndarray) -> np.ndarray:
        b = self._bin(np.asarray(x, dtype=float))
        inside = (b >= 0) & (b < self.bins)
        p = np.full(len(b), EPSILON)
        p[inside] = np.maximum(self.mass[b[inside]], EPSILON)
        return p

    def entropy(self) -> float:
        return _entropy(self.mass)


class ConfusionMatrix:
    """P(observed | predicted) with a pseudocount of 1 per cell."""

    def __init__(self, values: list, observed: np.ndarray, predicted: np.ndarray):
        self.index = {v: k for k, v in enumerate(values)}
        counts = np.ones((len(values), len(values)))
        np.add.at(
            counts,
            (
                [self.index[v] for v in predicted],
                [self.index[v] for v in observed],
            ),
            1,
        )
        self.matrix = counts / counts.sum(axis=1, keepdims=True)

    def __call__(self, observed: np.ndarray, predicted: np.ndarray) -> np.ndarray:
        p = np.zeros(len(observed))
        for r, (o, g) in enumerate(zip(observed, predicted, strict=True)):
            if o in self.index and g in self.index:
                p[r] = self.matrix[self.index[g], self.index[o]]
        return p


def _entropy(p: np.ndarray) -> float:
    p = np.asarray(p, dtype=float)
    p = p[p > 0]
    return float(-(p * np.log2(p)).sum())


def nominal_entropy(values: list, sample: pd.Series) -> float:
    """Entropy of category frequencies with a pseudocount of 1 per category."""
    counts = sample.value_counts().reindex(values, fill_value=0).to_numpy() + 1.0
    return _entropy(counts / counts.sum())


def surprisal(p: np.ndarray) -> np.ndarray:
    return -np.log2(np.maximum(p, EPSILON))


# --- per-feature learners ----------------------------------------------------


class _Constant:
    """Predicts the single training value (the authors' "parrot" learner)."""

    def fit(self, X, y):
        self.value = pd.Series(y).iloc[0]
        return self

    def predict(self, X):
        return np.full(len(X), self.value, dtype=object)


def _learner(kind: str, nominal: bool, seed: int):
    if kind == "svm_linear":
        if nominal:
            return SVC(kernel="linear", C=1.0)
        return TransformedTargetRegressor(
            SVR(kernel="linear", C=1.0, epsilon=0.1), transformer=StandardScaler()
        )
    if kind == "svm_rbf":
        if nominal:
            return SVC(kernel="rbf", C=1.0, gamma="auto")
        return TransformedTargetRegressor(
            SVR(kernel="rbf", C=1.0, gamma="auto", epsilon=0.1),
            transformer=StandardScaler(),
        )
    if kind == "tree":
        tree = (
            DecisionTreeClassifier(min_samples_leaf=2, random_state=seed)
            if nominal
            else DecisionTreeRegressor(min_samples_leaf=2, random_state=seed)
        )
        return _PrunedTree(tree, seed)
    raise ValueError(f"unknown learner {kind!r}; expected one of {LEARNERS}")


class _PrunedTree(BaseEstimator):
    """Tree whose cost-complexity pruning strength is chosen by 3-fold CV."""

    def __init__(self, tree=None, seed: int = 0, max_candidates: int = 20) -> None:
        self.tree = tree
        self.seed = seed
        self.max_candidates = max_candidates

    def fit(self, X, y):
        tree = clone(self.tree)
        alphas = tree.cost_complexity_pruning_path(X, y).ccp_alphas[:-1]
        alphas = np.unique(np.maximum(alphas, 0.0))
        if len(alphas) > self.max_candidates:
            alphas = np.quantile(alphas, np.linspace(0, 1, self.max_candidates))
        cv = KFold(3, shuffle=True, random_state=self.seed)
        if len(alphas) > 1 and len(y) >= 6:
            search = GridSearchCV(tree, {"ccp_alpha": alphas}, cv=cv)
            self.model_ = search.fit(X, y).best_estimator_
        else:
            self.model_ = tree.fit(X, y)
        return self

    def predict(self, X):
        return self.model_.predict(X)


# --- detector ----------------------------------------------------------------


class FRaCDetector(Detector):
    """FRaC normalised surprisal (higher = more anomalous)."""

    name = "FRaC"

    def __init__(
        self, learners: tuple[str, ...] = LEARNERS, folds: int = 10, seed: int = 0
    ) -> None:
        unknown = set(learners) - set(LEARNERS)
        if unknown:
            raise ValueError(f"unknown learners {sorted(unknown)}")
        self.learners, self.folds, self.seed = tuple(learners), folds, seed

    # types -------------------------------------------------------------------

    def _types(self, real: pd.DataFrame) -> None:
        self.nominal: dict[str, list] = {}
        self.numeric: list[str] = []
        for col in real.columns:
            values = real[col].dropna()
            n_unique = values.nunique()
            if n_unique <= 1:
                continue  # constant
            if is_categorical(real[col]) or n_unique <= 2:
                if n_unique == len(values):
                    continue  # ID-like
                self.nominal[col] = sorted(values.unique().tolist(), key=str)
            else:
                self.numeric.append(col)
        self.features = [
            c for c in real.columns if c in self.nominal or c in self.numeric
        ]
        if len(self.features) < 2:
            raise ValueError("FRaC needs at least two usable features")

    def _inputs(self, target: str) -> ColumnTransformer:
        numeric = [c for c in self.numeric if c != target]
        nominal = [c for c in self.nominal if c != target]
        parts = []
        if numeric:
            parts.append(
                (
                    "num",
                    make_pipeline(SimpleImputer(strategy="median"), StandardScaler()),
                    numeric,
                )
            )
        if nominal:
            parts.append(
                (
                    "nom",
                    OneHotEncoder(handle_unknown="ignore", sparse_output=False),
                    nominal,
                )
            )
        return ColumnTransformer(parts)

    def _model(self, target: str, kind: str, y: pd.Series):
        if y.nunique() == 1:
            return _Constant()
        return Pipeline(
            [
                ("inputs", self._inputs(target)),
                ("model", _learner(kind, target in self.nominal, self.seed)),
            ]
        )

    @staticmethod
    def _as_input(frame: pd.DataFrame, nominal: dict) -> pd.DataFrame:
        out = frame.copy()
        for col in nominal:
            out[col] = out[col].astype(str)
        return out

    # fit / score -------------------------------------------------------------

    def fit(self, real: pd.DataFrame) -> FRaCDetector:
        real = real.reset_index(drop=True)
        self._types(real)
        X = self._as_input(real[self.features], self.nominal)
        folds = KFold(min(self.folds, len(real)), shuffle=True, random_state=self.seed)
        self.models: dict[tuple[str, str], object] = {}
        self.error_models: dict[tuple[str, str], object] = {}
        self.entropy: dict[str, float] = {}
        for col in self.features:
            known = real[col].notna().to_numpy()
            y = real.loc[known, col]
            if col in self.nominal:
                self.entropy[col] = nominal_entropy(self.nominal[col], y)
            else:
                values = y.to_numpy(float)
                self.entropy[col] = SmoothedHistogram(
                    values, values.min(), values.max()
                ).entropy()
            Xc, yc = X.loc[known].reset_index(drop=True), y.reset_index(drop=True)
            for kind in self.learners:
                predicted = np.empty(len(yc), dtype=object)
                for train, held in folds.split(Xc):
                    model = self._model(col, kind, yc.iloc[train])
                    model.fit(Xc.iloc[train], yc.iloc[train])
                    predicted[held] = model.predict(Xc.iloc[held])
                self.error_models[col, kind] = self._error_model(col, yc, predicted)
                self.models[col, kind] = self._model(col, kind, yc).fit(Xc, yc)
        return self

    def _error_model(self, col: str, observed: pd.Series, predicted: np.ndarray):
        if col in self.nominal:
            return ConfusionMatrix(self.nominal[col], observed.to_numpy(), predicted)
        errors = observed.to_numpy(float) - predicted.astype(float)
        return SmoothedHistogram(errors, errors.min(), errors.max())

    def attribute(self, rows: pd.DataFrame) -> pd.DataFrame:
        rows = rows.reset_index(drop=True)
        X = self._as_input(rows[self.features], self.nominal)
        out = pd.DataFrame(0.0, index=rows.index, columns=list(rows.columns))
        for col in self.features:
            known = rows[col].notna().to_numpy()
            if not known.any():
                continue
            observed = rows.loc[known, col].to_numpy()
            for kind in self.learners:
                predicted = self.models[col, kind].predict(X.loc[known])
                error_model = self.error_models[col, kind]
                if col in self.nominal:
                    p = error_model(observed, predicted)
                else:
                    p = error_model(observed.astype(float) - predicted.astype(float))
                out.loc[known, col] += surprisal(p) - self.entropy[col]
        return out

    def score(self, rows: pd.DataFrame) -> np.ndarray:
        return self.attribute(rows).sum(axis=1).to_numpy()
