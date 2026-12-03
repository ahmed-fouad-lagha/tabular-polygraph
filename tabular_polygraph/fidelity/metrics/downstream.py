from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.metrics import f1_score, r2_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import LabelEncoder, OneHotEncoder, StandardScaler

from tabular_polygraph._config import (
    DEFAULT_DOWNSTREAM_CLASS_THRESHOLD,
    DEFAULT_DOWNSTREAM_N_ESTIMATORS,
    DEFAULT_DOWNSTREAM_TEST_FRAC,
)
from tabular_polygraph._types import Metric
from tabular_polygraph._utils import categorical_columns, numeric_columns

from . import register


def _label_keys(y: pd.Series, numeric: bool) -> pd.Series:
    """Comparable class labels: by value for a numeric real target (so 0 and
    0.0 match), by text otherwise."""
    return pd.to_numeric(y, errors="coerce") if numeric else y.astype(str)


@register
class Downstream(Metric):
    """Train-on-synthetic, test-on-real (TSTR) against a real baseline (TRR).

    With ``real_holdout`` (real rows the generator never saw) both models are
    tested on it and the real baseline trains on all of ``real``: a
    leakage-free estimate.  Without it, ``real`` is split internally; the test
    rows may then have been seen by the generator, which the result reports as
    ``leakage_free: False``.
    """

    name = "downstream"

    def __init__(
        self,
        target_col: str | None = None,
        random_state: int = 42,
        real_holdout: pd.DataFrame | None = None,
    ):
        self._target_col = target_col
        self._random_state = random_state
        self._real_holdout = real_holdout

    def required_column_types(self) -> set[str]:
        return {"all"}

    def validate(self, real: pd.DataFrame, synthetic: pd.DataFrame) -> str | None:
        if not self._target_col or self._target_col not in real.columns:
            return "No valid target column provided"
        return None

    def compute(
        self, real: pd.DataFrame, synthetic: pd.DataFrame, columns: list[str]
    ) -> dict:
        feature_cols = [c for c in columns if c != self._target_col]
        real = real[[self._target_col] + feature_cols].dropna().reset_index(drop=True)
        syn_full = (
            synthetic[[self._target_col] + feature_cols].dropna().reset_index(drop=True)
        )
        y_syn = syn_full[self._target_col]
        syn = syn_full[feature_cols]

        if len(real) < 50 or len(syn) < 10:
            return {"error": "Too few rows for TSTR evaluation"}

        y_real = real[self._target_col]
        X_real = real[feature_cols]
        target_numeric = pd.api.types.is_numeric_dtype(y_real)
        n_unique = y_real.nunique()
        if n_unique <= DEFAULT_DOWNSTREAM_CLASS_THRESHOLD:
            task = "class"
            metric_fn = f1_score
            metric_name = "f1_macro"
        else:
            task = "reg"
            metric_fn = r2_score
            metric_name = "r2"

        num_cols = numeric_columns(X_real)
        cat_cols = categorical_columns(X_real)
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
                                OneHotEncoder(
                                    handle_unknown="ignore", sparse_output=False
                                ),
                            ),
                        ]
                    ),
                    cat_cols,
                )
            )

        if not transformers:
            return {"error": "No valid features for TSTR"}

        preprocessor = ColumnTransformer(transformers)
        leakage_free = self._real_holdout is not None
        if self._real_holdout is not None:
            holdout = (
                self._real_holdout[[self._target_col] + feature_cols]
                .dropna()
                .reset_index(drop=True)
            )
            if len(holdout) < 10:
                return {"error": "Too few holdout rows for TSTR evaluation"}
            X_real_tr, y_real_tr = X_real, y_real
            X_test, y_test = holdout[feature_cols], holdout[self._target_col]
        else:
            X_real_tr, X_test, y_real_tr, y_test = train_test_split(
                X_real,
                y_real,
                test_size=DEFAULT_DOWNSTREAM_TEST_FRAC,
                random_state=self._random_state,
            )

        # Fit preprocessor on training split only to avoid leakage from test split
        preprocessor.fit(X_real_tr)
        X_syn_pre = preprocessor.transform(syn)
        X_real_pre = preprocessor.transform(X_real_tr)
        X_test_pre = preprocessor.transform(X_test)

        if task == "class":
            # Classes are those of the real training rows only, so the filter
            # below drops test classes that the real baseline never saw.
            le = LabelEncoder().fit(_label_keys(y_real_tr, target_numeric))
            y_real_enc = le.transform(_label_keys(y_real_tr, target_numeric))
            test_keys = _label_keys(y_test, target_numeric)
            # Holdout classes never seen in the real training rows cannot be
            # predicted by either model; they are left out of the test set.
            test_known = np.isin(test_keys, le.classes_)
            if test_known.sum() < 10:
                return {"error": "Too few test rows with labels seen in the real data"}
            X_test_pre = X_test_pre[test_known]
            y_test_enc = le.transform(test_keys[test_known])

            syn_keys = _label_keys(y_syn, target_numeric)
            known_mask = np.isin(syn_keys, le.classes_)
            if known_mask.sum() < 10:
                return {
                    "error": "Too few valid synthetic samples after label alignment"
                }
            y_syn_enc = le.transform(syn_keys[known_mask])

            rf_tstr = RandomForestClassifier(
                n_estimators=DEFAULT_DOWNSTREAM_N_ESTIMATORS,
                random_state=self._random_state,
            )
            rf_trr = RandomForestClassifier(
                n_estimators=DEFAULT_DOWNSTREAM_N_ESTIMATORS,
                random_state=self._random_state,
            )

            rf_tstr.fit(X_syn_pre[known_mask], y_syn_enc)
            rf_trr.fit(X_real_pre, y_real_enc)

            tstr = float(
                metric_fn(y_test_enc, rf_tstr.predict(X_test_pre), average="macro")
            )
            trr = float(
                metric_fn(y_test_enc, rf_trr.predict(X_test_pre), average="macro")
            )
        else:
            try:
                y_syn_num = y_syn.astype(float)
                y_real_tr_num = y_real_tr.astype(float)
                y_test_num = y_test.astype(float)
            except (ValueError, TypeError):
                return {"error": "Regression target column must be numeric"}

            rf_tstr = RandomForestRegressor(
                n_estimators=DEFAULT_DOWNSTREAM_N_ESTIMATORS,
                random_state=self._random_state,
            )
            rf_trr = RandomForestRegressor(
                n_estimators=DEFAULT_DOWNSTREAM_N_ESTIMATORS,
                random_state=self._random_state,
            )
            rf_tstr.fit(X_syn_pre, y_syn_num)
            rf_trr.fit(X_real_pre, y_real_tr_num)

            tstr = float(metric_fn(y_test_num, rf_tstr.predict(X_test_pre)))
            trr = float(metric_fn(y_test_num, rf_trr.predict(X_test_pre)))
            metric_name = "r2"

        ratio = round(tstr / max(abs(trr), 1e-6), 4)

        return {
            "target_col": self._target_col,
            "metric": metric_name,
            "task": task,
            "tstr_score": round(tstr, 4),
            "trr_score": round(trr, 4),
            "ratio": ratio,
            "leakage_free": leakage_free,
        }
