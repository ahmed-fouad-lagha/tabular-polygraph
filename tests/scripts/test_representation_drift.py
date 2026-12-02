"""Script 18: representation drift and group-wise false rejections."""

import importlib.util
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

SCRIPTS = Path(__file__).resolve().parents[2] / "scripts"
sys.path.insert(0, str(SCRIPTS))
_spec = importlib.util.spec_from_file_location(
    "representation_drift", SCRIPTS / "18_representation_drift.py"
)
mod = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(mod)


def test_numeric_groups_use_training_quartiles():
    train = pd.DataFrame({"age": np.arange(1, 101)})
    rows = pd.DataFrame({"age": [1, 30, 60, 99, 500]})
    labels = mod.group_labels(rows, "age", train)
    assert labels.nunique() == 4  # 500 falls in the open top quartile
    assert labels.iloc[3] == labels.iloc[4]
    assert mod.group_labels(pd.DataFrame({"sex": [1, 2]}), "sex", train).tolist() == [
        "1",
        "2",
    ]


def test_random_filter_shift_is_small_for_large_groups():
    groups = pd.Series(["a"] * 600 + ["b"] * 400)
    floor = mod.random_shift(groups, keep=900, seed=0)
    assert set(floor) == {"a", "b"}
    assert max(floor.values()) < 1.0  # percentage points


def test_seed_run_audits_the_datasets_own_columns_on_training_rows(monkeypatch):
    rng = np.random.default_rng(0)
    n = 500
    real = pd.DataFrame(
        {
            "row_id": np.arange(n),
            "sex": rng.choice(["1", "2"], n),
            "marriage": rng.choice(["1", "2", "3"], n),
            "age": rng.integers(20, 70, n),
            "limit": rng.normal(size=n),
        }
    )
    train, test = real.iloc[:350], real.iloc[350:]
    seen = {}
    monkeypatch.setattr(
        mod, "benchmark_cohort", lambda ds, n_rows, seed: (train, test, n)
    )

    def generate(frame, size, seed, gen):
        seen["generator_columns"] = list(frame.columns)
        seen["generator_rows"] = set(frame["row_id"])
        return frame.sample(size, replace=True, random_state=0).reset_index(drop=True)

    monkeypatch.setattr(mod, "generate", generate)
    rows = pd.DataFrame(mod.run_seed("credit", "toy", 42, n))
    assert seen["generator_columns"] == list(real.columns)  # nothing added
    assert seen["generator_rows"] == set(train["row_id"])
    assert set(rows["attribute"]) == {"sex", "marriage", "age"}
    assert rows.groupby("attribute")["n_test"].sum().eq(len(test)).all()
    assert rows["frr_genuine"].between(0, 1).all()


def test_gaps_only_compare_groups_large_enough():
    raw = pd.DataFrame(
        {
            "dataset": "d",
            "generator": "g",
            "attribute": "a",
            "seed": 42,
            "group": ["big1", "big2", "tiny"],
            "retention": 0.9,
            "n_synthetic": [500, 400, 5],
            "shift_pp": [1.0, -2.0, 30.0],
            "random_shift_pp": [0.5, 0.6, 5.0],
            "flag_rate_synthetic": [0.1, 0.2, 0.9],
            "n_test": [300, 200, 3],
            "frr_genuine": [0.04, 0.06, 1.0],
        }
    )
    row = mod.attribute_summary(raw).iloc[0]
    assert row["max_abs_shift_pp_mean"] == 2.0
    assert row["flag_rate_gap_synthetic_mean"] == pytest.approx(0.1)
    assert row["frr_gap_genuine_mean"] == pytest.approx(0.02)
    assert row["groups_compared_genuine_mean"] == 2
    assert np.isnan(row["max_abs_shift_pp_sem"])  # one seed: no spread
