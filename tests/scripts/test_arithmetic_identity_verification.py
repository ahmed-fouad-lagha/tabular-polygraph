"""Script 09: identity-violating synthetic rows and who flags them."""

import importlib.util
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

SCRIPTS = Path(__file__).resolve().parents[2] / "scripts"
sys.path.insert(0, str(SCRIPTS))
_spec = importlib.util.spec_from_file_location(
    "identity_verification", SCRIPTS / "09_arithmetic_identity_verification.py"
)
mod = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(mod)


def _online(n, rng):
    price = rng.uniform(5, 200, n)
    qty = rng.integers(1, 4, n)
    subtotal = price * qty
    tax = np.round(0.08 * subtotal, 2)
    return pd.DataFrame(
        {
            "category": rng.choice(["a", "b"], n),
            "list_price": price * 1.1,
            "purchase_price": price,
            "quantity": qty,
            "item_subtotal": subtotal,
            "item_tax": tax,
            "item_total": subtotal + tax,
        }
    )


def test_identity_error_is_zero_on_consistent_rows_and_large_when_broken():
    rows = _online(100, np.random.default_rng(0))
    assert mod.identity_error("online_purchases", rows).max() < 1e-12
    broken = rows.assign(item_total=rows["item_total"] * 1.5)
    assert (mod.identity_error("online_purchases", broken) > 0.3).all()


def test_datasets_without_identities_are_refused():
    with pytest.raises(ValueError, match="no arithmetic identities"):
        mod.identity_error("adult", pd.DataFrame({"x": [1.0]}))


def test_method_metrics_by_hand():
    violating = np.array([True, True, False, False])
    error = np.array([0.5, 0.2, 0.0, 0.0])
    out = {
        "flags": np.array([True, False, True, False]),
        "scores": error + [0, 0, 0.1, 0],
    }
    m = mod.method_metrics(violating, error, out)
    assert (m["recall_violating"], m["flag_rate_satisfying"], m["precision"]) == (
        0.5,
        0.5,
        0.5,
    )
    assert m["roc_auc"] == 1.0


def test_seed_run_reports_every_method_and_rules_catch_every_violation(monkeypatch):
    import _detection
    from _baselines import LOFDetector, LongRulesDetector

    rng = np.random.default_rng(1)
    real = _online(300, rng)
    monkeypatch.setattr(mod, "benchmark_cohort", lambda ds, n, seed: (real, None, 300))

    def generate(train, n, seed, gen):
        syn = train.sample(n, replace=True, random_state=0).reset_index(drop=True)
        syn.loc[: n // 2, "item_total"] *= 1.3  # half the rows break the identity
        return syn

    monkeypatch.setattr(mod, "generate", generate)
    monkeypatch.setattr(
        _detection,
        "comparators",
        lambda ds, seed: {
            "LOF": LOFDetector(),
            "Long et al. rules": LongRulesDetector.for_dataset(ds),
        },
    )
    rows = pd.DataFrame(mod.run_seed("online_purchases", "toy", 42, 300))
    assert set(rows["method"]) == {"HIF", "LOF", "Long et al. rules"}
    rules = rows.set_index("method").loc["Long et al. rules"]
    assert rules["recall_violating"] == 1.0 and rules["flag_rate_satisfying"] == 0.0
    assert rows["violation_rate"].iloc[0] == pytest.approx(151 / 300)
