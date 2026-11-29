"""HIFAuditor — stateful wrapper for the Hybrid Integrity Framework.

Two scoring modes are supported:

* ``calibration="conformal"`` (v2, default).  Part of the real data is held
  out.  Each layer produces a continuous raw score; the score is converted to
  a conformal p-value against the held-out real rows, so every layer is on the
  same scale (uniform on genuine data) and counts in line with its evidence.
  The layer p-values are aggregated and the flag threshold is set so that a
  target fraction of held-out real rows (``target_frr``) is rejected.
  Rules contribute a confidence-aware surprise instead of a hard veto.

* ``calibration="none"`` (v1, as originally submitted).  Penalties are
  aggregated with a geometric (or arithmetic) mean and rows are flagged at a
  fixed penalty threshold.  Use ``HIFConfig.legacy()`` to reproduce it.
"""

from __future__ import annotations

import logging
from typing import Any

import numpy as np
import pandas as pd

from tabular_polygraph._config import HIFConfig

from .binning import apply_binning as _apply_binning
from .binning import canonicalize_code_columns as _canonicalize_code_columns
from .binning import fit_binning as _fit_binning
from .calibration import aggregate_validities, conformal_pvalues, frr_threshold
from .nic import NeighborInvariantContinuity
from .rules import (
    attach_holdout_confidence,
    mine_implication_rules,
    rule_surprise_penalties,
    rule_violation_score,
)
from .sentinel import LogicalSentinelEnsemble, ManifoldEncoder

logger = logging.getLogger(__name__)

LAYERS: tuple[str, ...] = ("lse", "nic", "rules")
# Layers used by each ablation mode (see ``HIFConfig.ablation_mode``).
_ABLATION_LAYERS: dict[str, tuple[str, ...]] = {
    "full": LAYERS,
    "lse_only": ("lse",),
    "nic_only": ("nic",),
    "rules_only": ("rules",),
    "lse_nic": ("lse", "nic"),
    "lse_rules": ("lse", "rules"),
    "nic_rules": ("nic", "rules"),
}
MIN_ROWS_FOR_HOLDOUT = 50


class HIFAuditor:
    """Stateful HIF auditor with separate fit/score lifecycle.

    Fits a manifold encoder, LSE oracle, NIC auditor, and implication rules
    on *real* data, then scores *synthetic* data against the learned manifold.
    """

    def __init__(self, config: HIFConfig | None = None) -> None:
        self.config = config or HIFConfig()
        self.encoder: ManifoldEncoder | None = None
        self.oracle: LogicalSentinelEnsemble | None = None
        self.nic_auditor: NeighborInvariantContinuity | None = None
        self._bin_edges: dict[str, np.ndarray | None] = {}
        self._columns: list[str] = []
        self._valid_cols: list[str] = []
        self._skipped_cols: list[str] = []
        self._nic_targets: list[str] = []
        self._real_f: pd.DataFrame | None = None
        self.rules: list[dict[str, Any]] = []
        self._cal_raw: dict[str, np.ndarray] = {}
        self._cal_validity: np.ndarray | None = None
        self.threshold: float | None = None
        self.calibration_in_sample: bool = False
        self.n_calibration: int = 0
        self._is_fitted: bool = False

    # ── fitting ────────────────────────────────────────────────────────────

    @property
    def _conformal(self) -> bool:
        return self.config.calibration == "conformal"

    def fit(
        self,
        real: pd.DataFrame,
        columns: list[str] | None = None,
        calibration_data: pd.DataFrame | None = None,
    ) -> None:
        """Fit on ``real``.

        In conformal mode, ``calibration_data`` (held-out real rows) is used
        for calibration if given; otherwise ``calibration_fraction`` of
        ``real`` is held out.  Below ``MIN_ROWS_FOR_HOLDOUT`` rows the fit
        data doubles as calibration data (flagged as in-sample).
        """
        cfg = self.config
        if columns is None:
            columns = real.columns.tolist()

        fit_df, cal_df = real, None
        self.calibration_in_sample = False
        if self._conformal:
            if calibration_data is not None:
                cal_df = calibration_data
            elif len(real) >= MIN_ROWS_FOR_HOLDOUT and cfg.calibration_fraction > 0:
                rng = np.random.default_rng(cfg.random_state)
                order = rng.permutation(len(real))
                n_cal = max(int(round(cfg.calibration_fraction * len(real))), 1)
                cal_df = real.iloc[order[:n_cal]]
                fit_df = real.iloc[order[n_cal:]]
            else:
                cal_df = real
                self.calibration_in_sample = True

        self._fit_components(fit_df, columns)
        if self._conformal:
            assert cal_df is not None
            self._calibrate(cal_df)
        self._is_fitted = True

    def _fit_components(self, real: pd.DataFrame, columns: list[str]) -> None:
        cfg = self.config
        self._columns = columns
        self._valid_cols, self._skipped_cols = [], []
        for col in columns:
            if pd.api.types.is_numeric_dtype(real[col]):
                self._skipped_cols.append(col)
            else:
                self._valid_cols.append(col)

        self._bin_edges = _fit_binning(real[columns], columns)

        real_f = _apply_binning(real[columns], columns, self._bin_edges)
        self._real_f = real_f
        self.encoder = ManifoldEncoder()
        self.encoder.fit(real_f)
        x_real_cat = self.encoder.transform(real_f)

        self.oracle = LogicalSentinelEnsemble(
            top_n_hubs=cfg.hubs,
            max_depth=cfg.depth,
            random_state=cfg.random_state,
            confidence_percentile=cfg.confidence_percentile,
            config=cfg.lse,
        )
        self.oracle.fit(
            real_f,
            hif_epochs=cfg.epochs,
            verbose=cfg.verbose,
            x_precomputed=x_real_cat,
            potential_hubs=columns,
        )

        hubs = self.oracle.hubs
        if cfg.nic.targets == "all_numeric":
            self._nic_targets = list(self._skipped_cols)
        else:
            self._nic_targets = [c for c in self._skipped_cols if c not in hubs]
        self.nic_auditor = None
        if self._nic_targets:
            # Use ALL valid (categorical) columns for NIC context, not just hubs
            # Hubs are selected for categorical logic (LSE), not continuous prediction (NIC)
            cat_context_real = real_f[self._valid_cols] if self._valid_cols else real_f
            self.nic_auditor = NeighborInvariantContinuity(
                config=cfg.nic,
                random_state=cfg.random_state,
            )
            self.nic_auditor.fit(
                cat_context_real,
                real[self._nic_targets],
                x_precomputed=None,
                verbose=cfg.verbose,
                numeric_context=self._numeric_context(real),
            )

        if self._conformal:
            real_c = self._canonical(real_f)
            self.rules = mine_implication_rules(
                real_c,
                columns=columns,
                min_confidence=cfg.rules.min_confidence,
                min_support=cfg.rules.min_support,
                max_rules=cfg.rules.max_rules,
                min_lift=cfg.rules.min_lift,
                max_antecedents=cfg.rules.max_antecedents,
                random_state=cfg.random_state,
                pre_binned=True,
            )

    def _numeric_context(self, df: pd.DataFrame) -> pd.DataFrame | None:
        if self.config.nic.context == "all" and self._skipped_cols:
            return df[self._skipped_cols]
        return None

    def _canonical(self, df_f: pd.DataFrame) -> pd.DataFrame:
        assert self._real_f is not None
        _, out = _canonicalize_code_columns(self._real_f, df_f, self._columns)
        return out

    def _calibrate(self, cal: pd.DataFrame) -> None:
        cfg = self.config
        cal_f = self._canonical(
            _apply_binning(cal[self._columns], self._columns, self._bin_edges)
        )
        if self.rules and cfg.rules.penalty == "surprise":
            self.rules = attach_holdout_confidence(self.rules, cal_f)
        raw = self._layer_scores(cal)
        self._cal_raw = {k: v["raw"] for k, v in raw.items()}
        self.n_calibration = len(cal)
        layers = self._active_layers(raw)
        validity = self._validity(raw, layers, len(cal))
        self._cal_validity = validity
        self.threshold = frr_threshold(validity, cfg.aggregation, cfg.target_frr)

    # ── scoring ────────────────────────────────────────────────────────────

    def _layer_scores(self, df: pd.DataFrame) -> dict[str, dict[str, Any]]:
        """Raw per-layer scores (higher = more anomalous) plus attribution data."""
        assert self.encoder is not None and self.oracle is not None
        cfg = self.config
        n = len(df)
        df_f = _apply_binning(df[self._columns], self._columns, self._bin_edges)
        out: dict[str, dict[str, Any]] = {}

        x_cat = self.encoder.transform(df_f)
        _, cat_pen, meta = self.oracle.audit(df_f, x_precomputed=x_cat)
        hub_raw = meta.get("hub_raw", {})
        if hub_raw:
            hubs = list(hub_raw)
            mat = np.column_stack([hub_raw[h] for h in hubs])
            out["lse"] = {
                "raw": mat.max(axis=1),
                "penalty": cat_pen,
                "column": np.array(hubs, dtype=object)[mat.argmax(axis=1)],
                "traces": meta.get("traces", []),
            }

        if self.nic_auditor is not None and self.nic_auditor.regressors:
            cat_ctx = df_f[self._valid_cols] if self._valid_cols else df_f
            _, nic_pen = self.nic_auditor.score(
                cat_ctx,
                df[self._nic_targets],
                x_precomputed=None,
                numeric_context=self._numeric_context(df),
            )
            cols = list(self.nic_auditor.column_raw)
            if cols:
                mat = np.column_stack([self.nic_auditor.column_raw[c] for c in cols])
                out["nic"] = {
                    "raw": mat.max(axis=1),
                    "penalty": nic_pen,
                    "column": np.array(cols, dtype=object)[mat.argmax(axis=1)],
                }

        if self.rules:
            df_c = self._canonical(df_f)
            surprise, violated, top = rule_surprise_penalties(self.rules, df_c)
            if cfg.rules.penalty == "veto":
                surprise = violated.any(axis=1).astype(float)
            cons = np.array(
                [r["consequent_feature"] for r in self.rules] + [None], dtype=object
            )
            out["rules"] = {
                "raw": surprise,
                "penalty": violated.any(axis=1).astype(float),
                "column": cons[top],  # index -1 -> None
                "top_rule": top,
                "violated": violated,
            }
        for layer in out.values():
            assert len(layer["raw"]) == n
        return out

    def _active_layers(self, raw: dict[str, dict[str, Any]]) -> list[str]:
        wanted = _ABLATION_LAYERS[self.config.ablation_mode]
        return [k for k in wanted if k in raw]

    def _pvalues(self, raw: dict[str, dict[str, Any]], layers: list[str]):
        return {k: conformal_pvalues(self._cal_raw[k], raw[k]["raw"]) for k in layers}

    def _validity(
        self, raw: dict[str, dict[str, Any]], layers: list[str], n: int
    ) -> np.ndarray:
        if not layers:
            return np.ones(n)
        pv = self._pvalues(raw, layers)
        return aggregate_validities(
            [pv[k] for k in layers],
            self.config.aggregation,
            vote_alpha=self.config.target_frr,
        )

    def score(
        self,
        synthetic: pd.DataFrame,
        progress_callback: Any | None = None,
    ) -> dict:
        if not self._is_fitted:
            raise RuntimeError("HIFAuditor must be fitted before score().")
        if self._conformal:
            return self._score_conformal(synthetic)
        return self._score_legacy(synthetic, progress_callback)

    def _score_conformal(self, synthetic: pd.DataFrame) -> dict:
        cfg = self.config
        n = len(synthetic)
        raw = self._layer_scores(synthetic)
        layers = self._active_layers(raw)
        assert self.threshold is not None

        if layers:
            pv = self._pvalues(raw, layers)
            validity = aggregate_validities(
                [pv[k] for k in layers], cfg.aggregation, vote_alpha=cfg.target_frr
            )
            pmat = np.vstack([pv[k] for k in layers])
            weakest = pmat.argmin(axis=0)
            attr_layer = np.array(layers, dtype=object)[weakest]
            attr_col = np.empty(n, dtype=object)
            for i, k in enumerate(layers):
                sel = weakest == i
                attr_col[sel] = raw[k]["column"][sel]
        else:
            pv = {}
            validity = np.ones(n)
            attr_layer = np.full(n, None, dtype=object)
            attr_col = np.full(n, None, dtype=object)

        flags = validity < self.threshold
        attr_layer = np.where(flags, attr_layer, None)
        attr_col = np.where(flags, attr_col, None)
        row_penalties = 1.0 - validity
        rate_keys = {
            "lse": "lse_violation_rate",
            "nic": "nic_violation_rate",
            "rules": "rule_violation_rate",
        }
        layer_flag_rates = {
            rate_keys[k]: round(float((pv[k] < cfg.target_frr).mean()), 4)
            if k in pv
            else 0.0
            for k in LAYERS
        }
        rules_out = [
            {k: v for k, v in r.items() if k != "antecedents"} for r in self.rules
        ]
        rule_raw = raw.get("rules")
        violated = (
            rule_raw["violated"]
            if rule_raw is not None
            else np.zeros((n, 0), dtype=bool)
        )
        num_rule_rows = int(violated.any(axis=1).sum())
        top_rules, examples = self._rule_diagnostics(synthetic, violated)
        return {
            # v2: fraction of rows passing the calibrated audit (~1 - target_frr
            # on genuine data); mean_validity keeps the continuous summary.
            "hif_score": round(float(1.0 - flags.mean()), 4),
            "mean_validity": round(float(validity.mean()), 4),
            "row_penalties": row_penalties,
            "row_validity": validity,
            "row_flags": flags,
            "row_attribution_layer": attr_layer,
            "row_attribution": attr_col,
            "layer_pvalues": pv,
            "violation_rate": round(float(flags.mean()), 4),
            "mean_penalty": round(float(row_penalties.mean()), 4),
            "num_violations": int(flags.sum()),
            "violation_threshold": round(1.0 - float(self.threshold), 6),
            "validity_threshold": float(self.threshold),
            "target_frr": cfg.target_frr,
            "calibration": "conformal",
            "calibration_in_sample": self.calibration_in_sample,
            "n_calibration": self.n_calibration,
            **layer_flag_rates,
            "active_layers": layers,
            "num_rule_violations": num_rule_rows,
            "num_rules_mined": len(self.rules),
            "total_rule_hits": int(violated.sum()),
            "top_violated_rules": top_rules,
            "violation_examples": examples,
            "rules": rules_out,
            "hubs": list(self.oracle.hubs) if self.oracle else [],
            "hub_scores": dict(self.oracle.hub_scores) if self.oracle else {},
            "columns_used": self._valid_cols + self._skipped_cols,
            "traces": raw.get("lse", {}).get("traces", []),
            "ablation_mode": cfg.ablation_mode,
            "aggregation": cfg.aggregation,
        }

    def _rule_diagnostics(
        self, df: pd.DataFrame, violated: np.ndarray
    ) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
        """Most-violated rules and example rows, matching the v1 output."""
        cfg = self.config
        counts = violated.sum(axis=0)
        order = [j for j in np.argsort(-counts, kind="stable") if counts[j] > 0]
        top = [{**self.rules[j], "violation_count": int(counts[j])} for j in order]
        examples: list[dict[str, Any]] = []
        for j in order:
            rule = self.rules[j]
            for i in np.flatnonzero(violated[:, j])[:3]:
                if len(examples) >= cfg.rules.max_examples:
                    break
                examples.append(
                    {
                        "row_index": str(df.index[i]),
                        "antecedent": rule["antecedent_repr"],
                        "expected": f"{rule['consequent_feature']}="
                        f"{rule['consequent_value']}",
                        "actual": f"{rule['consequent_feature']}="
                        f"{df.iloc[i][rule['consequent_feature']]}",
                    }
                )
        return top[:10], examples

    def _score_legacy(
        self,
        synthetic: pd.DataFrame,
        progress_callback: Any | None = None,
    ) -> dict:
        """v1 scoring path, unchanged from the originally submitted version."""
        cfg = self.config
        columns = self._columns
        synthetic_f = _apply_binning(synthetic[columns], columns, self._bin_edges)

        if callable(progress_callback):
            progress_callback(1, 3, "Auditing Sentinels...")

        if self.encoder is None or self.oracle is None:
            raise RuntimeError(
                "HIFAuditor is not fully fitted — encoder or oracle is None"
            )
        x_syn_cat = self.encoder.transform(synthetic_f)
        _, cat_penalties, meta = self.oracle.audit(synthetic_f, x_precomputed=x_syn_cat)

        nic_violation_rate = 0.0
        nic_penalties = np.zeros(len(synthetic))

        nic_targets = self._nic_targets
        if callable(progress_callback):
            progress_callback(2, 3, "Auditing Continuity (NIC)...")

        if nic_targets and self.nic_auditor is not None and self.oracle is not None:
            # Use same categorical context as fit (all valid cols, not just hubs)
            cat_context_syn = (
                synthetic_f[self._valid_cols] if self._valid_cols else synthetic_f
            )
            _, nic_penalties_raw = self.nic_auditor.score(
                cat_context_syn,
                synthetic[nic_targets],
                x_precomputed=None,
                numeric_context=self._numeric_context(synthetic),
            )
            nic_penalties = nic_penalties_raw
            nic_violation_rate = (nic_penalties > cfg.violation_threshold).mean()

        if callable(progress_callback):
            progress_callback(3, 3, "Mining Implication Rules...")

        real_f, synthetic_f_norm = _canonicalize_code_columns(
            self._real_f, synthetic_f, columns
        )
        rule_result = rule_violation_score(
            real_f,
            synthetic_f_norm,
            columns=columns,
            min_confidence=cfg.rules.min_confidence,
            min_support=cfg.rules.min_support,
            max_rules=cfg.rules.max_rules,
            min_lift=cfg.rules.min_lift,
            max_antecedents=cfg.rules.max_antecedents,
            random_state=cfg.random_state,
            pre_binned=True,
        )
        rule_penalties = np.zeros(len(synthetic))
        if rule_result.get("num_rows_with_violations", 0) > 0:
            rule_penalties = rule_result.get(
                "row_violation_mask", np.zeros(len(synthetic))
            )

        eps = cfg.component_floor

        if cfg.ablation_mode == "lse_only":
            active_components = [np.clip(1.0 - cat_penalties, eps, 1.0)]
        elif cfg.ablation_mode == "nic_only":
            if nic_targets:
                active_components = [np.clip(1.0 - nic_penalties, eps, 1.0)]
            else:
                active_components = [np.ones(len(synthetic))]
        elif cfg.ablation_mode == "rules_only":
            active_components = [np.clip(1.0 - rule_penalties, eps, 1.0)]
        elif cfg.ablation_mode == "lse_nic":
            active_components = [np.clip(1.0 - cat_penalties, eps, 1.0)]
            if nic_targets:
                active_components.append(np.clip(1.0 - nic_penalties, eps, 1.0))
        else:
            active_components = [np.clip(1.0 - cat_penalties, eps, 1.0)]
            if nic_targets:
                active_components.append(np.clip(1.0 - nic_penalties, eps, 1.0))
            active_components.append(np.clip(1.0 - rule_penalties, eps, 1.0))

        if cfg.aggregation == "arithmetic":
            row_validity = np.asarray(sum(active_components) / len(active_components))
        else:
            log_sum = sum(np.log(c) for c in active_components)
            row_validity = np.asarray(np.exp(log_sum / len(active_components)))

        row_penalties = np.asarray(1.0 - row_validity)
        hif_score_val = row_validity.mean()

        num_violations = (row_penalties > cfg.violation_threshold).sum()
        violation_rate = float(num_violations / len(row_penalties))
        cat_violation_rate = (cat_penalties > cfg.violation_threshold).mean()

        return {
            "hif_score": round(float(hif_score_val), 4),
            "row_penalties": row_penalties,
            "row_flags": row_penalties > cfg.violation_threshold,
            "violation_rate": round(violation_rate, 4),
            "mean_penalty": round(float(row_penalties.mean()), 4),
            "num_violations": int(num_violations),
            "violation_threshold": cfg.violation_threshold,
            "calibration": "none",
            "lse_violation_rate": round(float(cat_violation_rate), 4),
            "nic_violation_rate": round(float(nic_violation_rate), 4),
            "rule_violation_rate": round(float(rule_result["rule_violation_rate"]), 4),
            "num_rule_violations": int(rule_result.get("num_rows_with_violations", 0)),
            "num_rules_mined": int(rule_result["num_rules_mined"]),
            "total_rule_hits": int(rule_result.get("total_rule_hits", 0)),
            "top_violated_rules": rule_result["top_violated_rules"],
            "violation_examples": rule_result["violation_examples"],
            "hubs": list(self.oracle.hubs),
            "hub_scores": dict(self.oracle.hub_scores),
            "columns_used": self._valid_cols + self._skipped_cols,
            "traces": meta.get("traces", []),
            "ablation_mode": cfg.ablation_mode,
            "aggregation": cfg.aggregation,
        }

    def run(
        self,
        real: pd.DataFrame,
        synthetic: pd.DataFrame,
        columns: list[str] | None = None,
    ) -> dict:
        """Convenience: fit on real data, then score synthetic."""
        self.fit(real, columns=columns)
        return self.score(synthetic)
