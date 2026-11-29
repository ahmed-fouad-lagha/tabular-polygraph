"""HIF orchestration entry point — functional ``hif_score`` wrapper."""

from __future__ import annotations

import logging
from dataclasses import replace
from typing import Any

import pandas as pd

from tabular_polygraph._config import HIFConfig

from .auditor import HIFAuditor

logger = logging.getLogger(__name__)

# Keyword arguments of ``hif_score`` mapped onto ``HIFConfig`` /
# ``RulesConfig`` fields.  Only arguments the caller actually passes override
# the base configuration, so ``legacy=True`` keeps every v1 default.
_TOP_LEVEL = {
    "hif_epochs": "epochs",
    "hif_hubs": "hubs",
    "hif_depth": "depth",
    "confidence_percentile": "confidence_percentile",
    "violation_threshold": "violation_threshold",
    "component_floor": "component_floor",
    "ablation_mode": "ablation_mode",
    "aggregation": "aggregation",
    "random_state": "random_state",
    "verbose": "verbose",
    "calibration": "calibration",
    "target_frr": "target_frr",
    "calibration_fraction": "calibration_fraction",
}
_RULES = {
    "rule_min_confidence": "min_confidence",
    "rule_min_support": "min_support",
    "rule_max_rules": "max_rules",
    "rule_min_lift": "min_lift",
    "rule_max_antecedents": "max_antecedents",
}


def build_hif_config(
    legacy: bool = False, base: HIFConfig | None = None, **overrides: Any
) -> HIFConfig:
    """Build a ``HIFConfig`` from ``hif_score``-style keyword arguments.

    ``base`` (or ``HIFConfig.legacy()`` / ``HIFConfig()``) supplies defaults;
    ``None`` values in ``overrides`` are ignored.
    """
    if base is None:
        base = HIFConfig.legacy() if legacy else HIFConfig()
    unknown = set(overrides) - set(_TOP_LEVEL) - set(_RULES)
    if unknown:
        raise TypeError(f"Unknown HIF option(s): {sorted(unknown)}")
    top = {
        _TOP_LEVEL[k]: v
        for k, v in overrides.items()
        if k in _TOP_LEVEL and v is not None
    }
    rules = {
        _RULES[k]: v for k, v in overrides.items() if k in _RULES and v is not None
    }
    if rules:
        top["rules"] = replace(base.rules, **rules)
    return replace(base, **top)


def hif_score(
    real: pd.DataFrame,
    synthetic: pd.DataFrame,
    columns: list[str] | None = None,
    *,
    config: HIFConfig | None = None,
    legacy: bool = False,
    calibration_data: pd.DataFrame | None = None,
    progress_callback: Any | None = None,
    **options: Any,
) -> dict:
    """Fit HIF on ``real`` and score ``synthetic``.

    Parameters
    ----------
    config
        Full configuration.  Keyword ``options`` (``hif_epochs``,
        ``target_frr``, ``rule_min_confidence``, ...) override it.
    legacy
        Start from the originally submitted (v1) configuration instead of the
        v2 defaults.  Ignored when ``config`` is given.
    calibration_data
        Held-out real rows used for conformal calibration (v2).  When omitted,
        ``calibration_fraction`` of ``real`` is held out internally.
    """
    cfg = build_hif_config(legacy=legacy, base=config, **options)
    auditor = HIFAuditor(cfg)
    auditor.fit(real, columns=columns, calibration_data=calibration_data)
    return auditor.score(synthetic, progress_callback=progress_callback)
