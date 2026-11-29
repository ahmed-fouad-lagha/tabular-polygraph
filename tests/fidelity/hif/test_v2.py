"""Tests for the revision (v2) HIF behaviour and the v1 legacy preset."""

import numpy as np
import pandas as pd
import pytest

from tabular_polygraph._config import HIFConfig
from tabular_polygraph.fidelity.hif import HIFAuditor, hif_score
from tabular_polygraph.fidelity.hif.calibration import (
    aggregate_validities,
    conformal_pvalues,
)
from tabular_polygraph.fidelity.hif.rules import (
    attach_holdout_confidence,
    rule_surprise_penalties,
)


def _identity_data(n: int, seed: int) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    price = rng.uniform(10, 100, n)
    qty = rng.integers(1, 10, n).astype(float)
    group = rng.choice(["a", "b", "c"], n)
    return pd.DataFrame(
        {"group": group, "price": price, "qty": qty, "total": price * qty}
    )


def test_conformal_pvalues_basic():
    cal = np.array([0.0, 0.0, 1.0, 2.0])
    p = conformal_pvalues(cal, np.array([0.0, 1.5, 5.0]))
    assert p[0] == pytest.approx(1.0)
    assert p[1] == pytest.approx(2 / 5)
    assert p[2] == pytest.approx(1 / 5)


@pytest.mark.parametrize(
    "method", ["geometric", "arithmetic", "harmonic", "product", "min", "vote"]
)
def test_aggregators_bounded_and_monotone(method):
    a = np.array([1.0, 0.5, 0.01])
    b = np.array([1.0, 0.5, 0.5])
    agg = aggregate_validities([a, b], method)
    assert np.all((agg >= 0) & (agg <= 1))
    assert agg[0] >= agg[2]


def test_gain_ranking_skips_majority_dominated_column():
    rng = np.random.default_rng(0)
    n = 600
    x = rng.choice(["p", "q", "r"], n)
    y = np.where(x == "p", "P", np.where(x == "q", "Q", "R"))
    dominated = np.where(rng.random(n) < 0.95, "US", "other")
    real = pd.DataFrame({"x": x, "y": y, "dominated": dominated})

    v1 = HIFAuditor(HIFConfig.legacy(hubs=3))
    v1.fit(real)
    v2 = HIFAuditor(HIFConfig(hubs=3))
    v2.fit(real)
    assert "dominated" in v1.oracle.hubs
    assert "dominated" not in v2.oracle.hubs
    assert set(v2.oracle.hubs) == {"x", "y"}


def test_v2_false_rejection_close_to_target_on_real_data():
    real = _identity_data(3000, 1)
    heldout = _identity_data(2000, 2)
    res = hif_score(real, heldout, random_state=0, target_frr=0.05)
    assert res["calibration"] == "conformal"
    assert 0.0 <= res["violation_rate"] <= 0.12


def test_v2_nic_numeric_context_catches_identity_break():
    real = _identity_data(2000, 3)
    syn = _identity_data(1000, 4)
    broken = syn.copy()
    broken["total"] = broken["total"].sample(frac=1, random_state=0).to_numpy()

    v2 = hif_score(real, broken, random_state=0)
    v1 = hif_score(real, broken, random_state=0, legacy=True)
    assert v2["violation_rate"] > 0.5
    assert v2["violation_rate"] > v1["violation_rate"]


def test_v2_attribution_only_on_flagged_rows():
    real = _identity_data(1500, 5)
    syn = _identity_data(500, 6)
    syn.loc[:99, "total"] = syn.loc[:99, "total"] * 3
    res = hif_score(real, syn, random_state=0)
    flags = np.asarray(res["row_flags"])
    attr = np.asarray(res["row_attribution"], dtype=object)
    assert all(a is None for a in attr[~flags])
    assert all(a is not None for a in attr[flags])
    assert set(res["row_attribution_layer"][flags]) <= {"lse", "nic", "rules"}


def test_rule_surprise_weights_by_holdout_confidence():
    rules = [
        {
            "antecedents": [{"feature": "a", "value": "1"}],
            "consequent_feature": "b",
            "consequent_value": "1",
            "confidence": 0.95,
        }
    ]
    holdout = pd.DataFrame({"a": ["1"] * 10, "b": ["1"] * 7 + ["0"] * 3})
    rules = attach_holdout_confidence(rules, holdout)
    assert rules[0]["holdout_matches"] == 10
    assert rules[0]["holdout_violations"] == 3
    assert rules[0]["holdout_confidence"] < 0.8

    df = pd.DataFrame({"a": ["1", "1", "0"], "b": ["0", "1", "0"]})
    surprise, violated, top = rule_surprise_penalties(rules, df)
    assert violated[:, 0].tolist() == [True, False, False]
    assert surprise[0] > 0 and surprise[1] == 0
    assert top.tolist() == [0, -1, -1]


def test_legacy_preset_matches_v1_settings():
    cfg = HIFConfig.legacy()
    assert cfg.calibration == "none"
    assert cfg.lse.hub_ranking == "accuracy"
    assert cfg.nic.context == "categorical"
    assert cfg.nic.targets == "non_hub"
    assert cfg.rules.penalty == "veto"
    real = _identity_data(300, 7)
    res = hif_score(real, real, random_state=0, legacy=True)
    assert res["calibration"] == "none"
    assert res["violation_threshold"] == 0.5
