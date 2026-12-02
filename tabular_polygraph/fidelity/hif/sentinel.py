"""
tabular_polygraph.fidelity.hif.sentinel
------------------------------------
Logical Sentinel Ensemble (LSE) — the categorical manifold auditor of HIF.

Discovers high-dependency "hub" columns and trains per-hub Random Forest
classifiers that learn categorical manifold laws.  Synthetic rows whose
manifold confidence falls below the learned floor are flagged as logical
ruptures.
"""

from __future__ import annotations

import logging
import warnings
from typing import Any

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import cross_val_score
from sklearn.preprocessing import OneHotEncoder

from tabular_polygraph._config import DEFAULT_LSE_MIN_SAMPLES_LEAF, LSEConfig

logger = logging.getLogger(__name__)

LSE_MIN_SAMPLES_LEAF = DEFAULT_LSE_MIN_SAMPLES_LEAF

__all__ = [
    "LSE_MIN_SAMPLES_LEAF",
    "ManifoldEncoder",
    "LogicalSentinelEnsemble",
]


class ManifoldEncoder:
    """One-hot encoding of binned columns with a column -> features map.

    Encoded features get positional names ``"<column index>:<category index>"``.
    Names derived from column and category labels (``f"{col}_{cat}"``) can be
    ambiguous: column ``age`` would claim ``age_group``'s features by prefix,
    and ``a`` + ``b_c`` collides with ``a_b`` + ``c``.  Positional names are
    unique, and ``feature_map`` is read from the encoder's ``categories_``.
    """

    def __init__(self) -> None:
        self.encoder = OneHotEncoder(handle_unknown="ignore", sparse_output=False)
        self.feature_names: list[str] = []
        self.feature_map: dict[str, list[str]] = {}
        self.is_fitted = False

    def fit(self, df: pd.DataFrame) -> None:
        """Fit the encoder on reference data and build the feature map."""
        if df.empty:
            return
        self.encoder.fit(df)
        self.feature_names, self.feature_map = [], {}
        for i, (col, cats) in enumerate(
            zip(df.columns, self.encoder.categories_, strict=True)
        ):
            names = [f"{i}:{j}" for j in range(len(cats))]
            self.feature_map[col] = names
            self.feature_names.extend(names)
        self.is_fitted = True

    def transform(self, df: pd.DataFrame) -> pd.DataFrame:
        """Project data into the reference subspace."""
        if not self.is_fitted:
            return pd.DataFrame(index=df.index)
        encoded = self.encoder.transform(df)
        return pd.DataFrame(encoded, columns=self.feature_names, index=df.index)


class LogicalSentinelEnsemble:
    """
    Neuro-Symbolic Integrity Oracle (LSE).
    Learns 'Manifold Laws' using Random Forest Sentinels on high-dependency hubs.
    """

    def __init__(
        self,
        top_n_hubs: int = 5,
        max_depth: int = 12,
        random_state: int = 42,
        confidence_percentile: float = 5.0,
        config: LSEConfig | None = None,
    ) -> None:
        self.config = config or LSEConfig()
        self.top_n_hubs = top_n_hubs
        self.max_depth = max_depth
        self.random_state = random_state
        self.confidence_percentile = confidence_percentile
        self.sentinels: dict[str, RandomForestClassifier] = {}
        self.hubs: list[str] = []
        self.confidence_floors: dict[str, float] = {}
        self.hub_scores: dict[str, float] = {}
        self.encoder = ManifoldEncoder()
        self.is_trained: bool = False

    def _discover_hubs(
        self,
        df: pd.DataFrame,
        x_encoded: pd.DataFrame,
        potential_hubs: list[str] | None = None,
    ) -> list[str]:
        """Select hub columns: those the rest of the row predicts best.

        Each candidate is scored by cross-validated accuracy expressed as the
        normalised gain over always predicting its majority value,
        ``(acc - majority) / (1 - majority)``: 0 means no better than the
        majority guess, 1 means perfect.  Raw accuracy would favour columns
        dominated by a single value.  Candidates below ``min_hub_gain`` are
        discarded; the top ``top_n_hubs`` remain.
        """
        cols = potential_hubs if potential_hubs is not None else df.columns
        scores = {}

        for hub_col in cols:
            other_cols = [c for c in df.columns if c != hub_col]
            hub_features = []
            for col in other_cols:
                hub_features.extend(self.encoder.feature_map.get(col, []))

            if not hub_features:
                continue

            X = x_encoded[hub_features]
            y = df[hub_col].astype(str)

            n_unique = len(y.unique())
            if n_unique < 2:
                continue

            if n_unique > self.config.high_cardinality_cap and n_unique > len(y) * 0.15:
                continue

            clf = RandomForestClassifier(
                n_estimators=self.config.n_estimators_discovery,
                max_depth=self.config.max_depth_discovery,
                min_samples_leaf=self.config.min_samples_leaf,
                random_state=self.random_state,
                max_features=self.config.max_features_discovery,
            )
            # Stratified CV: no more folds than the rarest value can fill.
            n_splits = max(2, min(self.config.cv_splits, int(y.value_counts().min())))
            try:
                with warnings.catch_warnings():
                    warnings.filterwarnings(
                        "ignore",
                        category=UserWarning,
                        module="sklearn.model_selection._split",
                    )
                    cv_scores = cross_val_score(
                        clf, X, y, cv=n_splits, scoring="accuracy"
                    )
                accuracy = float(cv_scores.mean())
            except (ValueError, TypeError):
                continue

            majority = float(y.value_counts(normalize=True).iloc[0])
            gain = (accuracy - majority) / max(1.0 - majority, 1e-12)
            # The gain must be significant, not noise: under "no better than
            # the majority guess" CV accuracy over n rows has standard error
            # sqrt(p (1 - p) / n), p the majority share (one-sided z-test).
            se = np.sqrt(majority * (1.0 - majority) / len(y))
            if (
                accuracy - majority <= self.config.hub_min_z * se
                or gain < self.config.min_hub_gain
            ):
                continue
            scores[hub_col] = gain

        self.hub_scores = dict(scores)
        sorted_hubs = sorted(scores.items(), key=lambda x: x[1], reverse=True)
        return [h[0] for h in sorted_hubs[: self.top_n_hubs]]

    def fit(
        self,
        df: pd.DataFrame,
        hif_epochs: int = 10,
        verbose: bool = True,
        x_precomputed: pd.DataFrame | None = None,
        potential_hubs: list[str] | None = None,
    ):
        """Train Sentinels using stateful manifold projection.

        Parameters
        ----------
        df : pd.DataFrame
            Binned real data (categorical hub candidates).
        hif_epochs : int
            Multiplier for the number of Random Forest trees per sentinel:
            ``n_trees = max(10, hif_epochs * 10)``.  This is NOT training
            epochs — RF classifiers are non-iterative.
        verbose : bool
            Print progress messages.
        x_precomputed : pd.DataFrame or None
            Pre-encoded categorical manifold (OneHot).
        potential_hubs : list[str] or None
            Subset of columns to consider as hub candidates.
        """
        self.encoder.fit(df)
        if x_precomputed is not None:
            x_encoded = x_precomputed
        else:
            x_encoded = self.encoder.transform(df)

        if verbose:
            logger.debug("Discovering Synergistic Manifold Hubs...")
        self.hubs = self._discover_hubs(df, x_encoded, potential_hubs=potential_hubs)

        if verbose:
            logger.debug(f"Hubs Selected: {self.hubs}")

        for hub_col in self.hubs:
            other_cols = [c for c in df.columns if c != hub_col]
            hub_features = []
            for col in other_cols:
                hub_features.extend(self.encoder.feature_map.get(col, []))

            X = x_encoded[hub_features]
            y = df[hub_col]

            if verbose:
                logger.debug(
                    f"Training Sentinel for Hub '{hub_col}' ({X.shape[1]} features)..."
                )

            n_trees = max(10, hif_epochs * 10)
            clf = RandomForestClassifier(
                n_estimators=n_trees,
                max_depth=self.max_depth,
                min_samples_leaf=self.config.min_samples_leaf,
                random_state=self.random_state,
                max_features=self.config.max_features_train,
                oob_score=True,
            )
            clf.fit(X, y)
            self.sentinels[hub_col] = clf
            if verbose:
                logger.debug(f"Training Sentinel for Hub '{hub_col}' complete.")

            oob_probs = clf.oob_decision_function_

            classes = clf.classes_
            y_str = y.astype(str).values
            probs_true = np.zeros(len(y))
            for idx, cls in enumerate(classes):
                mask = y_str == str(cls)
                if mask.any():
                    probs_true[mask] = oob_probs[mask, idx]

            self.confidence_floors[hub_col] = max(
                float(np.nanpercentile(probs_true, self.confidence_percentile)),
                self.config.confidence_floor,
            )

        self.is_trained = True

    def audit(
        self, df: pd.DataFrame, x_precomputed: pd.DataFrame | None = None
    ) -> tuple[float, np.ndarray, dict[str, Any]]:
        """Audit synthetic rows for 'Logical Ruptures' using reference manifold."""
        if not self.is_trained:
            raise ValueError("LogicalSentinelEnsemble must be fitted before audit().")

        row_penalties = np.zeros(len(df))
        hub_penalties: dict[str, np.ndarray] = {}
        hub_raw: dict[str, np.ndarray] = {}
        traces = []

        if x_precomputed is not None:
            x_encoded = x_precomputed
        else:
            x_encoded = self.encoder.transform(df)

        for hub_col in self.hubs:
            clf = self.sentinels[hub_col]
            X = x_encoded.reindex(columns=clf.feature_names_in_, fill_value=0)

            probs = clf.predict_proba(X)
            classes = clf.classes_
            observed_values = df[hub_col].astype(str).values

            probs_observed = np.zeros(len(df))
            for class_idx, class_val in enumerate(classes):
                mask = observed_values == str(class_val)
                if mask.any():
                    probs_observed[mask] = probs[mask, class_idx]

            floor = self.confidence_floors[hub_col]

            if floor > 1e-6:
                penalty = np.clip((floor - probs_observed) / floor, 0, 1)
            else:
                penalty = np.zeros(len(df))

            hub_penalties[hub_col] = penalty
            # Continuous score: log(floor / p_observed) (> 0 below the floor).
            hub_raw[hub_col] = np.log(max(floor, 1e-6)) - np.log(
                np.maximum(probs_observed, 1e-6)
            )
            row_penalties = 1.0 - (1.0 - row_penalties) * (1.0 - penalty)

            ruptures = penalty > 0.5
            if ruptures.any():
                traces.append(
                    {
                        "column": hub_col,
                        "violations": int(ruptures.sum()),
                        "mean_prob": float(probs_observed[ruptures].mean()),
                    }
                )

        hif_score_val = 1.0 - row_penalties.mean()
        avg_floor = (
            float(np.mean(list(self.confidence_floors.values())))
            if self.confidence_floors
            else 1.0
        )
        return (
            float(hif_score_val),
            row_penalties,
            {
                "traces": traces,
                "confidence_floors": self.confidence_floors,
                "avg_floor": avg_floor,
                "hub_penalties": hub_penalties,
                "hub_raw": hub_raw,
            },
        )
