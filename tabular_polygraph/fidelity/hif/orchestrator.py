"""HIF orchestration entry point — functional ``hif_score`` wrapper."""

from __future__ import annotations

from dataclasses import replace
from typing import Any

import pandas as pd

from tabular_polygraph._config import HIFConfig

from .auditor import HIFAuditor

# ``hif_score`` keyword options mapped onto ``HIFConfig`` / ``RulesConfig``
# fields.  Options left at ``None`` keep the base configuration's value.
_TOP_LEVEL = {
    "hif_epochs": "epochs",
    "hif_hubs": "hubs",
    "hif_depth": "depth",
    "confidence_percentile": "confidence_percentile",
    "ablation_mode": "ablation_mode",
    "aggregation": "aggregation",
    "random_state": "random_state",
    "verbose": "verbose",
    "target_frr": "target_frr",
    "calibration_fraction": "calibration_fraction",
}
_RULES = {
    "rule_min_confidence": "min_confidence",
    "rule_min_support": "min_support",
    "rule_max_rules": "max_rules",
    "rule_min_lift": "min_lift",
    "rule_max_antecedents": "max_antecedents",
    "rule_penalty": "penalty",
}


def build_hif_config(base: HIFConfig | None = None, **options: Any) -> HIFConfig:
    """Return ``base`` (default ``HIFConfig()``) with keyword ``options`` applied.

    Options are the ``hif_score`` keywords (``hif_hubs``, ``target_frr``,
    ``rule_min_confidence``, ...).  ``None`` values are ignored; unknown names
    raise ``TypeError``.
    """
    base = base or HIFConfig()
    unknown = set(options) - set(_TOP_LEVEL) - set(_RULES)
    if unknown:
        raise TypeError(f"Unknown HIF option(s): {sorted(unknown)}")
    top = {
        _TOP_LEVEL[k]: v
        for k, v in options.items()
        if k in _TOP_LEVEL and v is not None
    }
    rules = {_RULES[k]: v for k, v in options.items() if k in _RULES and v is not None}
    if rules:
        top["rules"] = replace(base.rules, **rules)
    return replace(base, **top)


def hif_score(
    real: pd.DataFrame,
    synthetic: pd.DataFrame,
    columns: list[str] | None = None,
    *,
    config: HIFConfig | None = None,
    calibration_data: pd.DataFrame | None = None,
    progress_callback: Any | None = None,
    **options: Any,
) -> dict:
    """Fit HIF on ``real`` and score ``synthetic``.

    Parameters
    ----------
    config
        Base configuration (default ``HIFConfig()``); keyword ``options``
        (``hif_hubs``, ``target_frr``, ``rule_min_confidence``, ...) override it.
    calibration_data
        Held-out real rows for calibration.  When omitted,
        ``calibration_fraction`` of ``real`` is held out internally.
    """
    cfg = build_hif_config(config, **options)
    auditor = HIFAuditor(cfg).fit(
        real, columns=columns, calibration_data=calibration_data
    )
    return auditor.score(synthetic, progress_callback=progress_callback)
