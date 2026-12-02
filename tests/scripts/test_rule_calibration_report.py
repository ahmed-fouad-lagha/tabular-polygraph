"""Script 23: calibration of HIF's rule layer."""

import importlib.util
import sys
from pathlib import Path

import numpy as np
import pandas as pd

SCRIPTS = Path(__file__).resolve().parents[2] / "scripts"
sys.path.insert(0, str(SCRIPTS))
_spec = importlib.util.spec_from_file_location(
    "rule_calibration", SCRIPTS / "23_rule_calibration_report.py"
)
mod = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(mod)


def test_pooled_check_compares_predicted_and_observed_violations():
    rules = pd.DataFrame(
        {
            "dataset": ["d", "d"],
            "support": [0.01, 0.02],
            "confidence": [1.0, 1.0],
            "holdout_confidence": [0.9, 0.8],
            "matches": [10, 5],
            "violations": [2, 1],
        }
    )
    row = mod.calibration_check(rules).iloc[0]
    assert row["observed_violations"] == 3
    assert row["expected_by_holdout_confidence"] == 2.0  # 10*0.1 + 5*0.2
    assert row["expected_by_mining_confidence"] == 0.0


def test_seed_run_covers_both_penalties_and_reports_the_rules(monkeypatch):
    rng = np.random.default_rng(0)
    n = 600
    group = rng.choice(["a", "b", "c"], n)
    x = rng.normal(size=n) + (group == "a") * 2
    real = pd.DataFrame(
        {
            "group": group,
            "kind": np.where(group == "a", "K1", "K2"),
            "x": x,
            "y": 2 * x + rng.normal(scale=0.1, size=n),
        }
    )
    monkeypatch.setattr(mod, "full_cohort", lambda ds, rows, seed: real)
    results, rules = mod.run_seed("toy", n, 42)
    assert [r["penalty"] for r in results] == list(mod.PENALTIES)
    for r in results:
        assert 0.0 <= r["hif_frr"] <= 0.2
        assert r["any_rule_violated_rate"] >= 0.0
        for strategy in mod.ERROR_TYPES:
            assert 0.0 <= r[f"{strategy}_roc_auc"] <= 1.0
    assert len(rules) == results[0]["n_rules"] > 0
    assert {"matches", "violations", "holdout_confidence"} <= set(rules.columns)
