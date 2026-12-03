"""HIFAuditor — stateful wrapper for the Hybrid Integrity Framework.

Fitting holds out part of the real data for calibration and fits three layers
on the rest:

* **LSE** — sentinel classifiers predicting each hub column from the others;
* **NIC** — regressors predicting each numeric column from all other columns;
* **rules** — high-confidence implication rules mined from the real data.

Each layer yields a continuous raw score per row (higher = less consistent).
Raw scores are turned into conformal p-values against the held-out real rows,
so every layer is uniform on genuine data and therefore on a common scale.
The per-layer p-values are aggregated (``HIFConfig.aggregation``) and rows
are flagged below a threshold that rejects ``target_frr`` of the held-out
real rows.  Each flagged row is attributed to the layer with the smallest
p-value and to the column that layer blames.
"""

from __future__ import annotations

import logging
from typing import Any

import numpy as np
import pandas as pd

from tabular_polygraph._config import HIFConfig
from tabular_polygraph._utils.columns import numeric_columns

from .binning import apply_binning, canonicalize_code_columns, fit_binning
from .calibration import (
    aggregate_validities,
    calibration_pvalues,
    conformal_pvalues,
    frr_threshold,
    robust_exceedance,
    weakest_layer,
)
from .nic import NeighborInvariantContinuity
from .rules import (
    attach_holdout_confidence,
    mine_implication_rules,
    rule_match_matrices,
    rule_surprise_penalties,
)
from .sentinel import LogicalSentinelEnsemble, ManifoldEncoder

logger = logging.getLogger(__name__)

LAYERS: tuple[str, ...] = ("lse", "nic", "rules")
# Layers used by each ablation mode (see ``HIFConfig.ablation_mode``).
ABLATION_LAYERS: dict[str, tuple[str, ...]] = {
    "full": LAYERS,
    "lse_only": ("lse",),
    "nic_only": ("nic",),
    "rules_only": ("rules",),
    "lse_nic": ("lse", "nic"),
    "lse_rules": ("lse", "rules"),
    "nic_rules": ("nic", "rules"),
}
_RATE_KEYS = {
    "lse": "lse_violation_rate",
    "nic": "nic_violation_rate",
    "rules": "rule_violation_rate",
}
# Below this many real rows no hold-out is made; the fit data doubles as
# calibration data and results report ``calibration_in_sample=True``.
MIN_ROWS_FOR_HOLDOUT = 50


class HIFAuditor:
    """Stateful HIF auditor with separate fit/score lifecycle."""

    def __init__(self, config: HIFConfig | None = None) -> None:
        self.config = config or HIFConfig()
        self.encoder: ManifoldEncoder | None = None
        self.oracle: LogicalSentinelEnsemble | None = None
        self.nic_auditor: NeighborInvariantContinuity | None = None
        self.rules: list[dict[str, Any]] = []
        self.threshold: float | None = None
        self.calibration_in_sample: bool = False
        self.n_calibration: int = 0
        self._bin_edges: dict[str, np.ndarray | None] = {}
        self._columns: list[str] = []
        self._categorical_cols: list[str] = []
        self._numeric_cols: list[str] = []
        self._real_binned: pd.DataFrame | None = None
        self._cal_raw: dict[str, np.ndarray] = {}
        self._cal_validity: np.ndarray = np.empty(0)
        self._layers: list[str] = []  # active layers, fixed at calibration
        self._is_fitted: bool = False

    # ── fitting ────────────────────────────────────────────────────────────

    def fit(
        self,
        real: pd.DataFrame,
        columns: list[str] | None = None,
        calibration_data: pd.DataFrame | None = None,
    ) -> HIFAuditor:
        """Fit the layers on ``real`` and calibrate on held-out real rows.

        ``calibration_data`` is used for calibration when given; otherwise
        ``calibration_fraction`` of ``real`` is held out at random.
        """
        cfg = self.config
        columns = list(real.columns) if columns is None else list(columns)

        fit_df, cal_df = real, real
        self.calibration_in_sample = False
        if calibration_data is not None:
            cal_df = calibration_data
        elif len(real) >= MIN_ROWS_FOR_HOLDOUT and cfg.calibration_fraction > 0:
            order = np.random.default_rng(cfg.random_state).permutation(len(real))
            n_cal = max(int(round(cfg.calibration_fraction * len(real))), 1)
            cal_df, fit_df = real.iloc[order[:n_cal]], real.iloc[order[n_cal:]]
        else:
            self.calibration_in_sample = True

        self._fit_layers(fit_df, columns)
        self._calibrate(cal_df)
        self._is_fitted = True
        return self

    def _fit_layers(self, real: pd.DataFrame, columns: list[str]) -> None:
        cfg = self.config
        self._columns = columns
        # Boolean columns are categorical, as everywhere else in the package.
        self._numeric_cols = numeric_columns(real[columns])
        self._categorical_cols = [c for c in columns if c not in self._numeric_cols]

        self._bin_edges = fit_binning(real[columns], columns)
        real_binned = apply_binning(real[columns], columns, self._bin_edges)
        self._real_binned = real_binned

        self.encoder = ManifoldEncoder()
        self.encoder.fit(real_binned)
        self.oracle = LogicalSentinelEnsemble(
            top_n_hubs=cfg.hubs,
            max_depth=cfg.depth,
            random_state=cfg.random_state,
            confidence_percentile=cfg.confidence_percentile,
            config=cfg.lse,
        )
        self.oracle.fit(
            real_binned,
            hif_epochs=cfg.epochs,
            verbose=cfg.verbose,
            x_precomputed=self.encoder.transform(real_binned),
            potential_hubs=columns,
        )

        self.nic_auditor = None
        if self._numeric_cols:
            self.nic_auditor = NeighborInvariantContinuity(
                config=cfg.nic, random_state=cfg.random_state
            )
            self.nic_auditor.fit(
                self._categorical_context(real_binned),
                real[self._numeric_cols],
                verbose=cfg.verbose,
                numeric_context=real[self._numeric_cols],
            )

        self.rules = self._mine_rules(self._canonical(real_binned), columns)

    def _mine_rules(
        self, canonical: pd.DataFrame, columns: list[str]
    ) -> list[dict[str, Any]]:
        """Mine rules on part of the fitting rows; estimate their confidence
        on the remaining fitting rows (``RulesConfig.holdout_fraction``).

        Mined confidences are optimistic (rules are selected for confidence
        >= min_confidence on the mining rows), hence the out-of-sample
        estimate.  Calibration rows are never used here.
        """
        cfg = self.config
        mine_df, holdout_df = canonical, canonical.iloc[0:0]
        n_holdout = int(round(cfg.rules.holdout_fraction * len(canonical)))
        if len(canonical) >= MIN_ROWS_FOR_HOLDOUT and n_holdout > 0:
            order = np.random.default_rng(cfg.random_state + 1).permutation(
                len(canonical)
            )
            holdout_df = canonical.iloc[order[:n_holdout]]
            mine_df = canonical.iloc[order[n_holdout:]]
        rules = mine_implication_rules(
            mine_df,
            columns=columns,
            min_confidence=cfg.rules.min_confidence,
            min_support=cfg.rules.min_support,
            max_rules=cfg.rules.max_rules,
            min_lift=cfg.rules.min_lift,
            max_antecedents=cfg.rules.max_antecedents,
            pre_binned=True,
        )
        # With no held-out rows the smoothed estimate equals the mining
        # confidence (holdout_matches = 0).
        return attach_holdout_confidence(rules, holdout_df)

    def _calibrate(self, cal: pd.DataFrame) -> None:
        cfg = self.config
        raw = self._layer_scores(cal)
        self._cal_raw = {k: v["raw"] for k, v in raw.items()}
        self.n_calibration = len(cal)
        # The layers are fixed here and reused when scoring, so calibration
        # and scoring always aggregate the same layers.
        self._layers = self._active_layers(raw)
        layers = self._layers
        pv = self._pvalues(raw, layers, calibration=True)
        self._cal_validity = self._aggregate(pv, layers, len(cal))
        self.threshold = frr_threshold(self._cal_validity, cfg.target_frr)

    # ── helpers ────────────────────────────────────────────────────────────

    def _bin(self, df: pd.DataFrame) -> pd.DataFrame:
        return apply_binning(df[self._columns], self._columns, self._bin_edges)

    def _canonical(self, binned: pd.DataFrame) -> pd.DataFrame:
        assert self._real_binned is not None
        _, out = canonicalize_code_columns(self._real_binned, binned, self._columns)
        return out

    def _categorical_context(self, binned: pd.DataFrame) -> pd.DataFrame:
        """Categorical NIC context: the categorical columns only (possibly none).

        Never the binned numeric columns: they include each NIC target's own
        bin, which would let NIC predict a column from itself.
        """
        return binned[self._categorical_cols]

    def _active_layers(self, raw: dict[str, dict[str, Any]]) -> list[str]:
        return [k for k in ABLATION_LAYERS[self.config.ablation_mode] if k in raw]

    def _pvalues(
        self,
        raw: dict[str, dict[str, Any]],
        layers: list[str],
        *,
        calibration: bool = False,
    ) -> dict[str, np.ndarray]:
        """Per-layer conformal p-values.

        ``calibration=True`` scores the calibration rows themselves with
        leave-one-out p-values; otherwise rows are scored against the stored
        calibration scores.
        """
        if calibration:
            return {k: calibration_pvalues(raw[k]["raw"]) for k in layers}
        return {k: conformal_pvalues(self._cal_raw[k], raw[k]["raw"]) for k in layers}

    def _aggregate(
        self, pv: dict[str, np.ndarray], layers: list[str], n: int
    ) -> np.ndarray:
        if not layers:
            return np.ones(n)
        return aggregate_validities(
            [pv[k] for k in layers],
            self.config.aggregation,
        )

    # ── scoring ────────────────────────────────────────────────────────────

    def _layer_scores(self, df: pd.DataFrame) -> dict[str, dict[str, Any]]:
        """Raw per-layer scores (higher = more anomalous) and the blamed column."""
        assert self.encoder is not None and self.oracle is not None
        binned = self._bin(df)
        out: dict[str, dict[str, Any]] = {}

        _, _, meta = self.oracle.audit(
            binned, x_precomputed=self.encoder.transform(binned)
        )
        hub_raw = meta["hub_raw"]
        if hub_raw:
            hubs = list(hub_raw)
            mat = np.column_stack([hub_raw[h] for h in hubs])
            out["lse"] = {
                "raw": mat.max(axis=1),
                "column": np.array(hubs, dtype=object)[mat.argmax(axis=1)],
                "traces": meta["traces"],
            }

        if self.nic_auditor is not None and self.nic_auditor.regressors:
            self.nic_auditor.score(
                self._categorical_context(binned),
                df[self._numeric_cols],
                numeric_context=df[self._numeric_cols],
            )
            cols = list(self.nic_auditor.column_raw)
            if cols:
                mat = np.column_stack([self.nic_auditor.column_raw[c] for c in cols])
                out["nic"] = {
                    "raw": mat.max(axis=1),
                    "column": np.array(cols, dtype=object)[mat.argmax(axis=1)],
                }

        if self.rules:
            canonical = self._canonical(binned)
            surprise, violated, top = rule_surprise_penalties(self.rules, canonical)
            if self.config.rules.penalty == "veto":
                surprise = violated.any(axis=1).astype(float)
            consequents = np.array(
                [r["consequent_feature"] for r in self.rules] + [None], dtype=object
            )
            out["rules"] = {
                "raw": surprise,
                "column": consequents[top],  # top == -1 -> None
                "violated": violated,
                "frame": canonical,
            }
        return out

    def score(
        self,
        synthetic: pd.DataFrame,
        progress_callback: Any | None = None,
    ) -> dict:
        """Score ``synthetic`` rows against the fitted, calibrated layers."""
        if not self._is_fitted:
            raise RuntimeError("HIFAuditor must be fitted before score().")
        assert self.threshold is not None and self.oracle is not None
        cfg = self.config
        n = len(synthetic)

        if callable(progress_callback):
            progress_callback(1, 2, "Scoring HIF layers...")
        raw = self._layer_scores(synthetic)
        if callable(progress_callback):
            progress_callback(2, 2, "Calibrating and aggregating...")

        layers = self._layers
        missing = [k for k in layers if k not in raw]
        if missing:
            raise RuntimeError(f"layers {missing} produced no scores for these rows")
        pv = self._pvalues(raw, layers)
        validity = self._aggregate(pv, layers, n)
        flags = validity < self.threshold

        attr_layer = np.full(n, None, dtype=object)
        attr_col = np.full(n, None, dtype=object)
        if layers:
            weakest = weakest_layer(
                np.vstack([pv[k] for k in layers]),
                np.vstack(
                    [robust_exceedance(self._cal_raw[k], raw[k]["raw"]) for k in layers]
                ),
            )
            for i, k in enumerate(layers):
                sel = flags & (weakest == i)
                attr_layer[sel] = k
                attr_col[sel] = raw[k]["column"][sel]

        # A layer the ablation mode leaves out is not reported (its rules
        # are mined during fitting but play no part in the audit).
        rule_layer = raw.get("rules") if "rules" in layers else None
        violated = (
            rule_layer["violated"]
            if rule_layer is not None
            else np.zeros((n, 0), dtype=bool)
        )
        top_rules, examples = self._rule_diagnostics(
            rule_layer["frame"] if rule_layer is not None else synthetic, violated
        )
        row_penalties = 1.0 - validity

        return {
            # Fraction of rows passing the audit (about 1 - target_frr on
            # genuine data); mean_validity is the continuous summary.
            "hif_score": round(float(1.0 - flags.mean()), 4) if n else 1.0,
            "mean_validity": round(float(validity.mean()), 4) if n else 1.0,
            "row_penalties": row_penalties,
            "row_validity": validity,
            "row_flags": flags,
            "row_attribution_layer": attr_layer,
            "row_attribution": attr_col,
            "layer_pvalues": pv,
            "violation_rate": round(float(flags.mean()), 4) if n else 0.0,
            "mean_penalty": round(float(row_penalties.mean()), 4) if n else 0.0,
            "num_violations": int(flags.sum()),
            "validity_threshold": float(self.threshold),
            # Aggregated validity of the held-out real rows: lets callers derive
            # flags at another target FRR without refitting (calibration.py).
            "calibration_validity": self._cal_validity,
            "target_frr": cfg.target_frr,
            "calibration_in_sample": self.calibration_in_sample,
            "n_calibration": self.n_calibration,
            **{
                _RATE_KEYS[k]: (
                    float("nan")  # left out by the ablation mode
                    if k not in ABLATION_LAYERS[cfg.ablation_mode]
                    else round(float((pv[k] < cfg.target_frr).mean()), 4)
                    if k in pv and n
                    else 0.0
                )
                for k in LAYERS
            },
            "active_layers": layers,
            "num_rule_violations": int(violated.any(axis=1).sum()),
            "num_rules_mined": len(self.rules) if "rules" in layers else 0,
            "total_rule_hits": int(violated.sum()),
            "top_violated_rules": top_rules,
            "violation_examples": examples,
            "rules": [
                {k: v for k, v in r.items() if k != "antecedents"} for r in self.rules
            ]
            if "rules" in layers
            else [],
            "hubs": list(self.oracle.hubs),
            "hub_scores": dict(self.oracle.hub_scores),
            "columns_used": self._categorical_cols + self._numeric_cols,
            "traces": raw.get("lse", {}).get("traces", []),
            "ablation_mode": cfg.ablation_mode,
            "aggregation": cfg.aggregation,
        }

    def rule_statistics(self, rows: pd.DataFrame) -> pd.DataFrame:
        """Each mined rule's mining statistics and its record on ``rows``.

        Columns: the rule, its support and confidence on the mining rows, its
        held-out confidence (the one its penalty uses), and on ``rows``: how
        many match its antecedent, how many of those violate it, and the
        resulting empirical confidence.  On fresh genuine rows this checks
        whether the held-out confidence is calibrated.
        """
        if not self._is_fitted:
            raise RuntimeError("HIFAuditor must be fitted before rule_statistics().")
        canonical = self._canonical(self._bin(rows))
        matched, violated = rule_match_matrices(self.rules, canonical)
        out = []
        for j, rule in enumerate(self.rules):
            m, v = int(matched[:, j].sum()), int(violated[:, j].sum())
            out.append(
                {
                    "antecedent": rule["antecedent_repr"],
                    "consequent": f"{rule['consequent_feature']}={rule['consequent_value']}",
                    "support": rule["support"],
                    "confidence": rule["confidence"],
                    "holdout_confidence": rule.get("holdout_confidence", np.nan),
                    "holdout_matches": rule.get("holdout_matches", np.nan),
                    "matches": m,
                    "violations": v,
                    "empirical_confidence": 1.0 - v / m if m else np.nan,
                }
            )
        return pd.DataFrame(out)

    def _rule_diagnostics(
        self, binned: pd.DataFrame, violated: np.ndarray
    ) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
        """Most-violated rules and example rows.

        ``binned`` is the binned, canonicalised frame the rules were checked
        on, so ``expected`` and ``actual`` are on the same scale.
        """
        counts = violated.sum(axis=0)
        order = [j for j in np.argsort(-counts, kind="stable") if counts[j] > 0]
        top = [{**self.rules[j], "violation_count": int(counts[j])} for j in order]
        examples: list[dict[str, Any]] = []
        for j in order:
            rule = self.rules[j]
            feature = rule["consequent_feature"]
            for i in np.flatnonzero(violated[:, j])[:3]:
                if len(examples) >= self.config.rules.max_examples:
                    break
                examples.append(
                    {
                        "row_index": str(binned.index[i]),
                        "antecedent": rule["antecedent_repr"],
                        "expected": f"{feature}={rule['consequent_value']}",
                        "actual": f"{feature}={binned.iloc[i][feature]}",
                    }
                )
        return top[:10], examples

    def run(
        self,
        real: pd.DataFrame,
        synthetic: pd.DataFrame,
        columns: list[str] | None = None,
    ) -> dict:
        """Convenience: fit on real data, then score synthetic."""
        return self.fit(real, columns=columns).score(synthetic)
