"""
tabular_polygraph.fidelity.hif.nic
-------------------------------
Neighbor-Invariant Continuity (NIC) auditor of HIF.

Audits continuous features against the categorical manifold using
non-linear regression.  Large reconstruction residuals signal
physically implausible numeric relations in synthetic data.
"""

from __future__ import annotations

import logging

import numpy as np
import pandas as pd
from scipy.stats import median_abs_deviation
from sklearn.decomposition import TruncatedSVD
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.model_selection import KFold, cross_val_predict
from sklearn.preprocessing import StandardScaler

from tabular_polygraph._config import NICConfig

from .sentinel import ManifoldEncoder

logger = logging.getLogger(__name__)

__all__ = [
    "NeighborInvariantContinuity",
]

MIN_CV_FOLDS = 2
# The SVD's floating-point sums depend on the BLAS thread count and CPU, so
# latent features differ by ~1e-13 between machines; a tree split between two
# nearly equal values then goes either way and flips flags.  Rounding the
# latent features removes that noise and makes NIC reproducible across thread
# counts and machines; 1e-6 is far below any meaningful difference in
# standardised features.
LATENT_DECIMALS = 6


class NeighborInvariantContinuity:
    """
    Neighbor-Invariant Continuity (NIC).
    Audits continuous features against categorical manifold using non-linear reconstruction.
    """

    def __init__(self, config: NICConfig | None = None, random_state: int = 42):
        self.config = config or NICConfig()
        self.regressors: dict[str, HistGradientBoostingRegressor] = {}
        self.scalers: dict[str, StandardScaler] = {}
        self.z_thresholds: dict[str, float] = {}
        self.gamma_scalings: dict[str, float] = {}
        self.marginal_references: dict[str, np.ndarray] = {}
        self.pca: TruncatedSVD | None = None
        self.latent_scaler = StandardScaler(with_mean=False)
        self.encoder = ManifoldEncoder()
        self.random_state = random_state
        # Other numeric columns used as extra predictors (leave-one-out).
        self.numeric_context_cols: list[str] = []
        self.numeric_context_scaler: StandardScaler | None = None
        self.column_penalties: dict[str, np.ndarray] = {}
        self.column_raw: dict[str, np.ndarray] = {}

    def _features(
        self, latent: np.ndarray, numeric_ctx: np.ndarray | None, target: str
    ) -> np.ndarray:
        """Latent categorical embedding plus every *other* numeric column."""
        if numeric_ctx is None or not self.numeric_context_cols:
            return latent
        keep = [i for i, c in enumerate(self.numeric_context_cols) if c != target]
        if not keep:
            return latent
        return np.hstack([latent, numeric_ctx[:, keep]])

    def _scale_numeric_context(
        self, numeric_df: pd.DataFrame | None, fit: bool
    ) -> np.ndarray | None:
        if numeric_df is None or not self.numeric_context_cols:
            return None
        values = numeric_df[self.numeric_context_cols].to_numpy(dtype=float)
        if fit:
            self.numeric_context_scaler = StandardScaler()
            return self.numeric_context_scaler.fit_transform(values)
        assert self.numeric_context_scaler is not None
        return self.numeric_context_scaler.transform(values)

    def _continuous_columns(self, continuous_df: pd.DataFrame) -> list[str]:
        return [c for c in continuous_df.columns if continuous_df[c].nunique() > 1]

    def _encoded_categorical(
        self,
        categorical_df: pd.DataFrame,
        x_precomputed: pd.DataFrame | None,
    ) -> pd.DataFrame:
        self.encoder.fit(categorical_df)
        if x_precomputed is not None:
            return x_precomputed
        return self.encoder.transform(categorical_df)

    def _fit_latent_projection(
        self, x_encoded: pd.DataFrame, verbose: bool
    ) -> tuple[np.ndarray | None, int]:
        n_feat = x_encoded.shape[1]
        n_samples = x_encoded.shape[0]
        if n_samples < 2:
            return None, 0
        if n_feat < 1:  # no categorical context: empty embedding
            self.pca = None
            return np.zeros((n_samples, 0)), 0

        dim_cap = self.config.latent_dim_cap
        n_comp = max(1, min(n_samples // 2, n_feat, dim_cap))
        if verbose:
            logger.debug(f"Spectral Embedding ({n_feat} -> {n_comp} target)...")

        self.pca = TruncatedSVD(
            n_components=n_comp,
            algorithm="randomized",
            random_state=self.random_state,
        )
        x_scaled = self.latent_scaler.fit_transform(x_encoded)
        latent = np.round(self.pca.fit_transform(x_scaled), LATENT_DECIMALS)
        if verbose:
            logger.debug(f"Spectral Embedding done ({n_comp} components).")

        return latent, n_comp

    def _fit_continuous_column(
        self,
        column_name: str,
        column_values: pd.Series,
        latent: np.ndarray,
        verbose: bool,
        numeric_ctx: np.ndarray | None = None,
    ) -> None:
        if verbose:
            logger.debug(f"Regressing variable '{column_name}'...")
        if self._features(latent, numeric_ctx, column_name).shape[1] == 0:
            # Nothing to predict this column from: it cannot be audited
            # conditionally (its marginal is checked elsewhere).
            return

        y_raw = np.asarray(column_values, dtype=float)
        valid_mask = ~np.isnan(y_raw)
        if not valid_mask.any():
            if verbose:
                logger.debug(f"Variable '{column_name}' skipped (all NaN).")
            return

        y_valid = y_raw[valid_mask]
        self.marginal_references[column_name] = np.sort(y_valid)
        latent_valid = self._features(latent, numeric_ctx, column_name)[valid_mask]

        if len(y_valid) < 2 * MIN_CV_FOLDS:
            return  # too few rows for out-of-fold residuals

        scaler = StandardScaler()
        y_scaled = scaler.fit_transform(y_valid.reshape(-1, 1)).ravel()
        cfg = self.config

        def make_regressor() -> HistGradientBoostingRegressor:
            return HistGradientBoostingRegressor(
                max_iter=cfg.max_iter,
                max_depth=cfg.max_depth,
                learning_rate=cfg.learning_rate,
                random_state=self.random_state,
                l2_regularization=cfg.l2_regularization,
            )

        # Residual statistics come from out-of-fold predictions (as in FRaC):
        # in-sample residuals are optimistic, most of all for columns the
        # booster overfits, which would distort NIC's per-column scaling.
        folds = KFold(
            n_splits=min(cfg.cv_folds, len(y_valid) // 2),
            shuffle=True,
            random_state=self.random_state,
        )
        y_oof = cross_val_predict(make_regressor(), latent_valid, y_scaled, cv=folds)
        if float(np.std(y_oof)) < cfg.collapse_threshold:
            # Near-constant out-of-fold predictions: the other columns carry
            # no conditional signal for this one, so it is not audited.
            if verbose:
                logger.debug(f"Variable '{column_name}' skipped (no signal).")
            return
        residuals = np.abs(y_scaled - y_oof)

        reg = make_regressor()
        reg.fit(latent_valid, y_scaled)
        if verbose:
            logger.debug(f"Regressing variable '{column_name}' complete.")
        self.regressors[column_name] = reg
        self.scalers[column_name] = scaler

        mad = float(median_abs_deviation(residuals))
        med = float(np.median(residuals))
        p_z = float(np.percentile(residuals, cfg.z_percentile))
        self.z_thresholds[column_name] = max(p_z, med + 2.0 * mad)
        p_gamma = float(np.percentile(residuals, cfg.gamma_percentile))
        self.gamma_scalings[column_name] = max(
            max(p_gamma, 2.0 * self.z_thresholds[column_name]), 3.0 * mad, 0.1
        )

    def fit(
        self,
        categorical_df: pd.DataFrame,
        continuous_df: pd.DataFrame,
        x_precomputed: pd.DataFrame | None = None,
        verbose: bool = True,
        numeric_context: pd.DataFrame | None = None,
    ) -> None:
        """Fit non-linear regressors on the training manifold.

        ``numeric_context`` supplies numeric columns used as additional
        predictors; each target is predicted from all *other* columns.
        """
        valid_cols = self._continuous_columns(continuous_df)
        if not valid_cols:
            return
        if numeric_context is not None:
            self.numeric_context_cols = self._continuous_columns(numeric_context)
        numeric_ctx = self._scale_numeric_context(numeric_context, fit=True)

        active_df = continuous_df[valid_cols]
        x_encoded = self._encoded_categorical(categorical_df, x_precomputed)
        latent, _ = self._fit_latent_projection(x_encoded, verbose)
        if latent is None:
            return

        self.regressors = {}
        for col in active_df.columns:
            self._fit_continuous_column(
                col, active_df[col], latent, verbose, numeric_ctx=numeric_ctx
            )

    def score(
        self,
        categorical_df: pd.DataFrame,
        continuous_df: pd.DataFrame,
        x_precomputed: pd.DataFrame | None = None,
        numeric_context: pd.DataFrame | None = None,
    ) -> tuple[float, np.ndarray]:
        """Score continuous features for manifold continuity violations."""
        if not self.regressors:
            raise ValueError(
                "NeighborInvariantContinuity must be fitted before score()."
            )

        if self.pca is None:  # fitted without categorical context
            latent = np.zeros((len(continuous_df), 0))
        else:
            if x_precomputed is not None:
                x_aligned = x_precomputed
            else:
                x_aligned = self.encoder.transform(categorical_df)
            x_scaled = self.latent_scaler.transform(x_aligned)
            latent = np.round(self.pca.transform(x_scaled), LATENT_DECIMALS)
        numeric_ctx = self._scale_numeric_context(numeric_context, fit=False)
        row_penalties = np.zeros(len(continuous_df))
        self.column_penalties = {}
        self.column_raw = {}

        for col in continuous_df.columns:
            if col not in self.regressors:
                continue

            y = continuous_df[col].values
            valid_mask = ~np.isnan(y)
            if not valid_mask.any():
                # Missing values carry no evidence (raw 0), as below; the
                # column stays so every frame is scored on the same columns.
                self.column_raw[col] = np.zeros(len(y))
                self.column_penalties[col] = np.zeros(len(y))
                continue

            y_valid = y[valid_mask]
            latent_valid = self._features(latent, numeric_ctx, col)[valid_mask]

            y_scaled = self.scalers[col].transform(y_valid.reshape(-1, 1)).flatten()
            y_pred = self.regressors[col].predict(latent_valid)
            residuals = np.abs(y_scaled - y_pred)

            col_raw = np.zeros(len(y))
            col_raw[valid_mask] = (residuals - self.z_thresholds[col]) / (
                self.gamma_scalings[col]
            )
            col_penalty = np.clip(col_raw, 0, 1)
            self.column_raw[col] = col_raw

            self.column_penalties[col] = col_penalty
            row_penalties = np.maximum(row_penalties, col_penalty)

        return float(1.0 - row_penalties.mean()), row_penalties
