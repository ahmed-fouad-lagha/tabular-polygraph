from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.neighbors import NearestNeighbors
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from tabular_polygraph._config import (
    DEFAULT_ALPHA_BETA_MAX_ROWS,
    DEFAULT_ALPHA_BETA_MIN_ROWS,
    DEFAULT_ALPHA_BETA_N_STEPS,
)
from tabular_polygraph._types import Metric

from . import register


def _encode(real: pd.DataFrame, syn: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
    num_cols = real.select_dtypes(include=[np.number]).columns.tolist()
    cat_cols = real.select_dtypes(exclude=[np.number]).columns.tolist()

    transformers = []
    if num_cols:
        transformers.append(
            (
                "num",
                Pipeline(
                    [
                        ("imputer", SimpleImputer(strategy="median")),
                        ("scaler", StandardScaler()),
                    ]
                ),
                num_cols,
            )
        )
    if cat_cols:
        transformers.append(
            (
                "cat",
                Pipeline(
                    [
                        ("imputer", SimpleImputer(strategy="most_frequent")),
                        (
                            "ohe",
                            OneHotEncoder(handle_unknown="ignore", sparse_output=False),
                        ),
                    ]
                ),
                cat_cols,
            )
        )

    if not transformers:
        return np.array([]), np.array([])

    preprocessor = ColumnTransformer(transformers)
    real_t = preprocessor.fit_transform(real)
    syn_t = preprocessor.transform(syn)
    return real_t.astype(float), syn_t.astype(float)


def alpha_beta_scores(
    X: np.ndarray, X_syn: np.ndarray, n_steps: int = DEFAULT_ALPHA_BETA_N_STEPS
) -> tuple[float, float]:
    """alpha-precision and beta-recall (Alaa et al., ICML 2022), naive variant.

    A line-by-line port of synthcity's ``AlphaPrecision.metrics`` (v0.2.12)
    on already-encoded matrices of equal length, without the one-class
    embedding:

    * alpha-precision: share of synthetic points within the alpha-quantile
      radius of the real data around the real centre, compared with alpha.
    * beta-recall: a real point counts as covered when its nearest synthetic
      point is closer than its nearest other real point *and* lies within the
      beta-quantile radius (around the synthetic centre) of the distances of
      those nearest synthetic points.

    Each curve is summarised as ``1 - sum|alpha - curve| / sum(alpha)``.
    """
    alphas = np.linspace(0, 1, n_steps)
    emb_center = np.mean(X, axis=0)
    synth_center = np.mean(X_syn, axis=0)

    radii = np.quantile(np.sqrt(np.sum((X - emb_center) ** 2, axis=1)), alphas)
    synth_to_center = np.sqrt(np.sum((X_syn - emb_center) ** 2, axis=1))

    real_to_real = NearestNeighbors(n_neighbors=2, p=2).fit(X).kneighbors(X)[0][:, 1]
    real_to_synth, real_to_synth_idx = (
        NearestNeighbors(n_neighbors=1, p=2).fit(X_syn).kneighbors(X)
    )
    real_to_synth = real_to_synth[:, 0]
    real_synth_closest_d = np.sqrt(
        np.sum((X_syn[real_to_synth_idx[:, 0]] - synth_center) ** 2, axis=1)
    )
    closest_synth_radii = np.quantile(real_synth_closest_d, alphas)

    precision_curve = np.array([(synth_to_center <= r).mean() for r in radii])
    coverage_curve = np.array(
        [
            ((real_to_synth <= real_to_real) & (real_synth_closest_d <= r)).mean()
            for r in closest_synth_radii
        ]
    )
    denom = np.sum(alphas)
    alpha_precision = 1 - np.sum(np.abs(alphas - precision_curve)) / denom
    beta_recall = 1 - np.sum(np.abs(alphas - coverage_curve)) / denom
    return float(alpha_precision), float(beta_recall)


def authenticity_score(X: np.ndarray, X_syn: np.ndarray) -> float:
    """Authenticity (Alaa et al., ICML 2022): share of authentic synthetic rows.

    For a synthetic row, let x* be its nearest real row.  The synthetic row is
    authentic if it is farther from x* than x* is from its own nearest other
    real row; otherwise it sits as close to a training record as real records
    sit to each other, i.e. it looks memorised.  An exact copy (distance 0) is
    never authentic.  (synthcity 0.2.12 indexes the real-to-real distances by
    synthetic indices here, so this follows the paper, not that code.)
    """
    real_to_real = NearestNeighbors(n_neighbors=2, p=2).fit(X).kneighbors(X)[0][:, 1]
    synth_to_real, nearest_real = (
        NearestNeighbors(n_neighbors=1, p=2).fit(X).kneighbors(X_syn)
    )
    authentic = synth_to_real[:, 0] > real_to_real[nearest_real[:, 0]]
    return float(authentic.mean())


@register
class AlphaBeta(Metric):
    name = "alpha_beta"

    def __init__(self, random_state: int = 42):
        self._random_state = random_state

    def validate(self, real: pd.DataFrame, synthetic: pd.DataFrame) -> str | None:
        if len(real) < DEFAULT_ALPHA_BETA_MIN_ROWS:
            return f"Too few real rows: {len(real)} < {DEFAULT_ALPHA_BETA_MIN_ROWS}"
        if len(synthetic) < DEFAULT_ALPHA_BETA_MIN_ROWS:
            return f"Too few synthetic rows: {len(synthetic)} < {DEFAULT_ALPHA_BETA_MIN_ROWS}"
        return None

    def compute(
        self, real: pd.DataFrame, synthetic: pd.DataFrame, columns: list[str]
    ) -> dict:
        real, synthetic = real[columns], synthetic[columns]
        n_min = min(len(real), len(synthetic), DEFAULT_ALPHA_BETA_MAX_ROWS)
        if n_min < DEFAULT_ALPHA_BETA_MIN_ROWS:
            return {"alpha_precision": None, "beta_recall": None, "authenticity": None}

        real_s = real.sample(n_min, random_state=self._random_state).reset_index(
            drop=True
        )
        syn_s = synthetic.sample(n_min, random_state=self._random_state).reset_index(
            drop=True
        )

        X, X_syn = _encode(real_s, syn_s)
        n = len(X)
        if n < DEFAULT_ALPHA_BETA_MIN_ROWS or len(X_syn) != n:
            return {"alpha_precision": None, "beta_recall": None, "authenticity": None}

        alpha_precision, beta_recall = alpha_beta_scores(X, X_syn)
        authenticity = authenticity_score(X, X_syn)

        return {
            "alpha_precision": float(alpha_precision),
            "beta_recall": float(beta_recall),
            "authenticity": authenticity,
        }
