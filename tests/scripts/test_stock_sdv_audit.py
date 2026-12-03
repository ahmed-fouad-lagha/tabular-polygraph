"""Script 17: stock SDV Gaussian copula audit on the identity datasets."""

import importlib.util
import sys
from pathlib import Path

import numpy as np
import pandas as pd

SCRIPTS = Path(__file__).resolve().parents[2] / "scripts"
sys.path.insert(0, str(SCRIPTS))
_spec = importlib.util.spec_from_file_location(
    "stock_sdv_audit", SCRIPTS / "17_stock_sdv_audit.py"
)
mod = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(mod)


def _purchases(n=8):
    price = np.linspace(10, 80, n)
    qty = np.arange(1, n + 1)
    tax = 0.1 * price * qty
    return pd.DataFrame(
        {
            "purchase_price": price,
            "quantity": qty,
            "item_subtotal": price * qty,
            "item_tax": tax,
            "item_total": price * qty + tax,
        }
    )


def test_identity_audit_uses_script_09s_identities():
    rows = _purchases()
    rows.loc[[0, 1], "item_total"] *= 1.5  # two rows break item_total
    hif = {
        "row_flags": [True, True, True] + [False] * 5,
        # higher anomaly score (1 - validity) for the broken rows
        "row_validity": [0.1, 0.2, 0.5] + [0.9] * 5,
    }
    out = mod.identity_audit("online_purchases", rows, hif)
    assert out["base_violation_rate"] == 2 / 8
    assert out["flag_rate"] == 3 / 8
    assert out["confirmation_rate_flagged"] == 2 / 3
    assert out["confirmation_rate_unflagged"] == 0.0
    assert out["spearman_score_severity"] > 0.5


def test_seeds_give_different_sdv_cohorts():
    import pytest

    pytest.importorskip("sdv")
    rng = np.random.default_rng(0)
    real = pd.DataFrame({"x": rng.normal(size=200), "g": rng.choice(["a", "b"], 200)})
    a = mod.generate_sdv_gaussian(real, 50, seed=42)
    b = mod.generate_sdv_gaussian(real, 50, seed=43)
    assert list(a.columns) == list(real.columns) and len(a) == 50
    assert not a.equals(b)
    pd.testing.assert_frame_equal(a, mod.generate_sdv_gaussian(real, 50, seed=42))
