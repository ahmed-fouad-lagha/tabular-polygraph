"""HIF configuration: validation, legacy preset, builder and metric passthrough."""

import argparse

import numpy as np
import pandas as pd
import pytest

from tabular_polygraph._config import HIFConfig, LSEConfig, NICConfig, RulesConfig
from tabular_polygraph.cli.helpers import _hif_mode_from_args
from tabular_polygraph.fidelity.hif.orchestrator import build_hif_config
from tabular_polygraph.fidelity.metrics.hif import HIFMetric


@pytest.mark.parametrize(
    "factory",
    [
        lambda: HIFConfig(calibration="conformall"),
        lambda: HIFConfig(aggregation="median"),
        lambda: HIFConfig(ablation_mode="everything"),
        lambda: HIFConfig(target_frr=0.0),
        lambda: HIFConfig(calibration_fraction=1.0),
        lambda: HIFConfig(calibration="none", aggregation="min"),
        lambda: NICConfig(context="numeric"),
        lambda: LSEConfig(hub_ranking="auc"),
        lambda: RulesConfig(penalty="soft"),
    ],
)
def test_invalid_modes_rejected(factory):
    with pytest.raises(ValueError):
        factory()


def test_legacy_overrides_use_replace():
    cfg = HIFConfig.legacy(hubs=3, random_state=7)
    assert cfg.is_legacy and cfg.hubs == 3 and cfg.random_state == 7
    assert cfg.rules.penalty == "veto"
    with pytest.raises(TypeError):
        HIFConfig.legacy(not_a_field=1)


def test_build_hif_config_keeps_base_and_ignores_none():
    cfg = build_hif_config(
        legacy=True, hif_hubs=4, target_frr=None, rule_min_confidence=0.9
    )
    assert cfg.is_legacy
    assert cfg.hubs == 4
    assert cfg.rules.min_confidence == 0.9
    assert cfg.rules.penalty == "veto"  # untouched legacy rule setting
    assert HIFConfig.legacy().rules.min_confidence == 0.95  # base not mutated


def test_build_hif_config_rejects_unknown_option():
    with pytest.raises(TypeError, match="hif_hubz"):
        build_hif_config(hif_hubz=3)


def test_hif_metric_passes_full_config():
    rng = np.random.default_rng(0)
    real = pd.DataFrame({"a": rng.choice(["x", "y"], 200), "b": rng.normal(size=200)})
    legacy = HIFMetric(HIFConfig.legacy()).compute(real, real, ["a", "b"])
    v2 = HIFMetric(HIFConfig()).compute(real, real, ["a", "b"])
    assert legacy["calibration"] == "none"
    assert v2["calibration"] == "conformal"


def test_cli_hif_mode_validation():
    ok = _hif_mode_from_args(argparse.Namespace(hif_legacy=False, hif_target_frr=0.1))
    assert ok == {"hif_legacy": False, "hif_target_frr": 0.1}
    with pytest.raises(ValueError):
        _hif_mode_from_args(argparse.Namespace(hif_legacy=False, hif_target_frr=1.5))
    with pytest.raises(ValueError):
        _hif_mode_from_args(argparse.Namespace(hif_legacy=True, hif_target_frr=0.1))
