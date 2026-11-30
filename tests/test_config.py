"""HIF configuration: validation, option builder and configuration plumbing."""

import argparse

import numpy as np
import pandas as pd
import pytest

from tabular_polygraph._config import HIFConfig, RulesConfig
from tabular_polygraph.cli.helpers import _hif_options_from_args
from tabular_polygraph.fidelity.hif.orchestrator import build_hif_config
from tabular_polygraph.fidelity.metrics.hif import HIFMetric


@pytest.mark.parametrize(
    "factory",
    [
        lambda: HIFConfig(aggregation="median"),
        lambda: HIFConfig(ablation_mode="everything"),
        lambda: HIFConfig(target_frr=0.0),
        lambda: HIFConfig(calibration_fraction=1.0),
        lambda: RulesConfig(penalty="soft"),
    ],
)
def test_invalid_settings_rejected(factory):
    with pytest.raises(ValueError):
        factory()


def test_build_hif_config_applies_options_without_mutating_base():
    base = HIFConfig()
    cfg = build_hif_config(base, hif_hubs=4, target_frr=None, rule_min_confidence=0.9)
    assert cfg.hubs == 4
    assert cfg.target_frr == base.target_frr
    assert cfg.rules.min_confidence == 0.9
    assert base.rules.min_confidence == 0.95


def test_build_hif_config_rejects_unknown_option():
    with pytest.raises(TypeError, match="hif_hubz"):
        build_hif_config(hif_hubz=3)


def test_hif_metric_uses_full_config():
    rng = np.random.default_rng(0)
    real = pd.DataFrame({"a": rng.choice(["x", "y"], 200), "b": rng.normal(size=200)})
    out = HIFMetric(HIFConfig(target_frr=0.2)).compute(real, real, ["a", "b"])
    assert out["target_frr"] == 0.2


def test_fidelity_report_respects_supplied_hif_config(monkeypatch):
    from tabular_polygraph.fidelity import pipeline

    captured = {}

    class _Stop(Exception):
        pass

    def fake_init(self, config):
        captured["cfg"] = config
        raise _Stop

    monkeypatch.setattr(pipeline.FidelityPipeline, "__init__", fake_init)
    cfg = HIFConfig(
        epochs=50, hubs=8, random_state=7, rules=RulesConfig(min_confidence=0.9)
    )
    with pytest.raises(_Stop):
        pipeline.fidelity_report(pd.DataFrame(), pd.DataFrame(), hif_config=cfg)
    hif = captured["cfg"].hif
    assert (hif.epochs, hif.hubs, hif.random_state) == (50, 8, 7)
    assert hif.rules.min_confidence == 0.9
    assert captured["cfg"].random_state == 7

    with pytest.raises(_Stop):
        pipeline.fidelity_report(pd.DataFrame(), pd.DataFrame(), hif_hubs=3)
    assert captured["cfg"].hif.hubs == 3
    assert captured["cfg"].random_state == 42


def test_cli_hif_options_validation():
    ok = _hif_options_from_args(argparse.Namespace(hif_target_frr=0.1))
    assert ok == {"hif_target_frr": 0.1}
    assert _hif_options_from_args(argparse.Namespace()) == {"hif_target_frr": None}
    with pytest.raises(ValueError):
        _hif_options_from_args(argparse.Namespace(hif_target_frr=1.5))
