"""ALSO: attribute-wise learning for scoring outliers (Paulheim & Meusel,
"A decomposition of the outlier detection problem into a set of supervised
learning problems", Machine Learning 100:509-531, 2015).

Implemented from the paper (Section 3, Algorithm 1, Section 4.2):

* attributes are z-standardised (Section 3.1);
* for each attribute k a model m_k predicts it from all other attributes;
  10-fold cross-validated predictions (Algorithm 1, Section 4.2) give the
  root relative squared error R_k = sqrt(sum_j (i_jk - m_k(i_j))^2 /
  sum_j (i_jk - mean_k)^2), pooled over folds with the overall mean
  (footnote 5), and the weight w_k = 1 - min(1, R_k) (Eq. 4); a constant
  attribute gets weight 0 (footnote 5);
* the outlier score is o(i) = sqrt( sum_k w_k (i_k - i'_k)^2 / sum_k w_k )
  (Eq. 3), with i'_k the model's prediction.

The paper's best learner is WEKA's M5' (pruned model tree, minimum leaf size
4).  scikit-learn has no M5'; the stand-in is a regression tree with at least
4 rows per leaf whose cost-complexity pruning is chosen by 3-fold
cross-validation (``PrunedTree``).  It lacks M5''s linear models in the
leaves and their smoothing.  ``learner="linear"`` gives the paper's linear
regression variant.

Adaptations, disclosed:

* inductive scoring: the paper scores its training rows with their
  out-of-fold predictions; here the folds only estimate R_k and w_k, and the
  models refitted on all training rows score new rows (held-out real or
  synthetic), so calibration and test rows are scored by the same function;
* categorical attributes, which the paper leaves to future work (Section 6):
  a classifier predicts class probabilities and the squared error is the
  Brier score sum_c (p_c - [i_k = c])^2, divided by its mean under the
  class-prior predictor (the Gini impurity).  For numeric z-scores the same
  division by the variance is implicit, so both kinds share one scale, and
  R_k against the class-prior predictor keeps the "worse than the mean
  predictor gets weight 0" rule.  Categorical inputs are one-hot encoded;
* missing input values take the training median; a missing target value
  contributes 0.

``attribute`` returns the addends w_k e_k / sum_k w_k of Eq. 3 (the paper's
Table 5 explains outliers by its largest addends); they sum to o(i)^2.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.model_selection import KFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder
from sklearn.tree import DecisionTreeClassifier, DecisionTreeRegressor

from .base import Detector, PrunedTree, is_categorical

LEARNERS = ("tree", "linear")


class ALSODetector(Detector):
    """ALSO outlier score (higher = more anomalous)."""

    name = "ALSO"

    def __init__(self, learner: str = "tree", folds: int = 10, seed: int = 0) -> None:
        if learner not in LEARNERS:
            raise ValueError(f"learner must be one of {LEARNERS}, got {learner!r}")
        self.learner, self.folds, self.seed = learner, folds, seed

    # encoding ----------------------------------------------------------------

    def _standardise(self, rows: pd.DataFrame) -> pd.DataFrame:
        out = rows[self.columns].copy()
        for col in self.numeric:
            out[col] = (out[col].astype(float) - self.mean[col]) / self.std[col]
        for col in self.categorical:
            out[col] = out[col].astype(str)
        return out

    def _model(self, target: str):
        numeric = [c for c in self.numeric if c != target]
        categorical = [c for c in self.categorical if c != target]
        parts = []
        if numeric:
            parts.append(("num", SimpleImputer(strategy="median"), numeric))
        if categorical:
            parts.append(
                (
                    "cat",
                    OneHotEncoder(handle_unknown="ignore", sparse_output=False),
                    categorical,
                )
            )
        nominal = target in self.categorical
        if self.learner == "linear":
            estimator = (
                LogisticRegression(max_iter=1000) if nominal else LinearRegression()
            )
        else:
            tree = (
                DecisionTreeClassifier(min_samples_leaf=4, random_state=self.seed)
                if nominal
                else DecisionTreeRegressor(min_samples_leaf=4, random_state=self.seed)
            )
            estimator = PrunedTree(tree, self.seed)
        return Pipeline([("inputs", ColumnTransformer(parts)), ("model", estimator)])

    # errors ------------------------------------------------------------------

    def _errors(self, target: str, model, X: pd.DataFrame, y: pd.Series) -> np.ndarray:
        """Squared error of each row (numeric: z-space; nominal: Brier)."""
        if target in self.numeric:
            return (y.to_numpy(float) - model.predict(X).astype(float)) ** 2
        proba = model.predict_proba(X)
        index = {c: i for i, c in enumerate(model.classes_)}
        onehot = np.zeros_like(proba)
        unseen = np.zeros(len(y), dtype=bool)
        for r, value in enumerate(y.to_numpy()):
            if value in index:
                onehot[r, index[value]] = 1.0
            else:
                unseen[r] = True  # a class the model never saw has probability 0
        return ((proba - onehot) ** 2).sum(axis=1) + unseen

    def _baseline_errors(self, target: str, y: pd.Series) -> np.ndarray:
        """Squared error of the mean / class-prior predictor."""
        if target in self.numeric:
            return (y.to_numpy(float) - y.to_numpy(float).mean()) ** 2
        prior = y.value_counts(normalize=True)
        p = y.map(prior).to_numpy(float)
        return (prior**2).sum() - 2 * p + 1.0

    # fit / score -------------------------------------------------------------

    def fit(self, real: pd.DataFrame) -> ALSODetector:
        real = real.reset_index(drop=True)
        self.columns = list(real.columns)
        self.categorical = [c for c in real.columns if is_categorical(real[c])]
        self.numeric = [c for c in real.columns if c not in self.categorical]
        self.mean = real[self.numeric].astype(float).mean()
        self.std = real[self.numeric].astype(float).std(ddof=0).replace(0.0, 1.0)
        X = self._standardise(real)
        folds = KFold(min(self.folds, len(real)), shuffle=True, random_state=self.seed)
        self.weight: dict[str, float] = {}
        self.scale: dict[str, float] = {}
        self.models: dict[str, object] = {}
        for col in self.columns:
            known = X[col].notna().to_numpy() & real[col].notna().to_numpy()
            Xk, yk = (
                X.loc[known].reset_index(drop=True),
                X.loc[known, col].reset_index(drop=True),
            )
            if yk.nunique() <= 1:
                self.weight[col] = 0.0  # constant attribute (footnote 5)
                continue
            errors = np.empty(len(yk))
            for train, held in folds.split(Xk):
                model = self._model(col).fit(Xk.iloc[train], yk.iloc[train])
                errors[held] = self._errors(col, model, Xk.iloc[held], yk.iloc[held])
            baseline = self._baseline_errors(col, yk)
            rrse = float(np.sqrt(errors.sum() / baseline.sum()))
            self.weight[col] = 1.0 - min(1.0, rrse)
            self.scale[col] = float(baseline.mean())
            if self.weight[col] > 0:
                self.models[col] = self._model(col).fit(Xk, yk)
        return self

    def attribute(self, rows: pd.DataFrame) -> pd.DataFrame:
        rows = rows.reset_index(drop=True)
        out = pd.DataFrame(0.0, index=rows.index, columns=self.columns)
        total = sum(self.weight.values())
        if total == 0:
            return out
        X = self._standardise(rows)
        for col, model in self.models.items():
            known = rows[col].notna().to_numpy()
            if not known.any():
                continue
            errors = self._errors(col, model, X.loc[known], X.loc[known, col])
            out.loc[known, col] = self.weight[col] * errors / self.scale[col] / total
        return out

    def score(self, rows: pd.DataFrame) -> np.ndarray:
        return np.sqrt(self.attribute(rows).sum(axis=1).to_numpy())
