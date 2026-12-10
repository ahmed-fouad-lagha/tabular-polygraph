"""Script 26: per-row detail of HIF on identity-violating rows."""

import importlib.util
import sys
from pathlib import Path

import numpy as np
import pandas as pd

SCRIPTS = Path(__file__).resolve().parents[2] / "scripts"
sys.path.insert(0, str(SCRIPTS))
_spec = importlib.util.spec_from_file_location(
    "identity_violation_detail", SCRIPTS / "26_identity_violation_detail.py"
)
mod = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(mod)


COLS = {"supermarket_sales": 10, "online_purchases": 10}


def _raw(n=200, seed=0, dataset="supermarket_sales"):
    rng = np.random.default_rng(seed)
    error = np.where(rng.random(n) < 0.2, 0.0, 10 ** rng.uniform(-2.5, 0.5, n))
    violating = error > mod.RELATIVE_TOLERANCE
    flag = violating & (error > 0.1)
    pair = rng.random(n) < 0.5
    return pd.DataFrame(
        {
            "dataset": dataset,
            "generator": "vine",
            "seed": 42,
            "violating": violating,
            "max_relative_error": error,
            "trivially_satisfying": error == 0,
            "flag": flag,
            "score": error + pair,
            "violated_columns": np.where(violating, "a|b", ""),
            "blamed_in_violated": flag,
            "nearest_real_distance": np.where(violating, 0.1, 3.0),
            "group_violating": pair,
            "blamed_in_group": pair & flag,
            "p_lse": np.where(pair, 0.01, 0.6),
            "p_nic": rng.random(n),
            "p_rules": np.ones(n),
        }
    )


def test_per_seed_recall_and_size_bins():
    raw = _raw()
    row = mod.per_seed(raw, COLS).iloc[0]
    viol = raw["violating"]
    assert row["recall"] == raw.loc[viol, "flag"].mean()
    # flags only above 0.1 relative error: small bins zero, large bins one
    assert row["recall_size1"] == 0.0
    assert row["recall_size3"] == 1.0
    assert sum(row[f"n_size{k}"] for k in range(4)) == viol.sum()
    assert row["distance_satisfying"] == 3.0
    assert row["satisfying_trivial_share"] == 1.0


def test_per_seed_pairing_auc_per_layer():
    row = mod.per_seed(_raw(), COLS).iloc[0]
    assert row["pairing_auc_lse"] == 1.0  # p_lse separates the pairing
    assert row["pairing_auc_rules"] == 0.5  # constant p-value
    assert 0.0 <= row["pairing_rate"] <= 1.0


def test_rates_on_too_few_rows_are_left_out():
    raw = _raw(n=200)
    raw["violating"] = False
    raw.loc[:4, "violating"] = True  # five violating rows < MIN_CASES
    row = mod.per_seed(raw, COLS).iloc[0]
    assert np.isnan(row["recall"])


def test_no_pairing_columns_without_groups():
    row = mod.per_seed(_raw(dataset="online_purchases"), COLS).iloc[0]
    assert "pairing_rate" not in row or np.isnan(row["pairing_rate"])


def test_tuples_join_group_columns():
    rows = pd.DataFrame({"branch": ["A", "B"], "city": ["X", "Y"]})
    assert list(mod._tuples(rows, ("branch", "city"))) == ["A||X", "B||Y"]


def test_attribution_chance_and_error_shares():
    raw = _raw()
    row = mod.per_seed(raw, COLS).iloc[0]
    assert np.isclose(row["attribution_chance"], 0.2)  # 2 of 10 columns
    viol = raw["violating"]
    err = raw.loc[viol, "max_relative_error"]
    assert np.isclose(row["error_below_1pct"], (err < 0.01).mean())
    assert np.isclose(row["error_median"], err.median())
    # branch and city out of 10 columns
    assert np.isclose(row["pairing_attribution_chance"], 0.2)
