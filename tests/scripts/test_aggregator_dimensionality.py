"""Script 25: HIF's aggregators across the number of attributes."""

import importlib.util
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

SCRIPTS = Path(__file__).resolve().parents[2] / "scripts"
sys.path.insert(0, str(SCRIPTS))

from _detection import ERROR_TYPES  # noqa: E402

_spec = importlib.util.spec_from_file_location(
    "aggregator_dimensionality", SCRIPTS / "25_aggregator_dimensionality.py"
)
mod = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(mod)


def _table(n=300, n_num=14, n_cat=10, seed=0):
    rng = np.random.default_rng(seed)
    cols = {f"x{i}": rng.normal(size=n) for i in range(n_num)}
    cols |= {f"g{i}": rng.choice(["a", "b", "c"], n) for i in range(n_cat)}
    names = list(cols)
    order = rng.permutation(len(names))  # interleave the types
    return pd.DataFrame({names[i]: cols[names[i]] for i in order})


def test_subsets_are_nested_and_keep_the_numeric_share():
    real = _table()
    subsets = mod.column_subsets(real, (24, 4, 8, 12, 16), seed=42)
    assert list(subsets) == [4, 8, 12, 16, 24]
    n_numeric = {w: sum(c.startswith("x") for c in cols) for w, cols in subsets.items()}
    assert n_numeric == {4: 2, 8: 5, 12: 7, 16: 9, 24: 14}  # round(w * 14 / 24)
    widths = list(subsets)
    for small, large in zip(widths, widths[1:], strict=False):
        assert set(subsets[small]) < set(subsets[large])
    for cols in subsets.values():  # the table's column order
        assert cols == [c for c in real.columns if c in cols]
    assert subsets[24] == list(real.columns)


def test_subsets_depend_on_the_seed():
    real = _table()
    a = mod.column_subsets(real, (8,), seed=42)[8]
    b = mod.column_subsets(real, (8,), seed=43)[8]
    assert a != b and a == mod.column_subsets(real, (8,), seed=42)[8]


def test_every_subset_has_two_numeric_and_one_categorical_column():
    # 3 numeric of 12: the share alone would give 0 numeric at width 2-3.
    real = _table(n_num=3, n_cat=9)
    for width, cols in mod.column_subsets(real, (2, 3, 4, 12), seed=0).items():
        n_num = sum(c.startswith("x") for c in cols)
        assert len(cols) == width
        assert n_num >= min(2, width - 1) and width - n_num >= 1


def test_subsets_of_a_one_type_table():
    real = _table(n_num=5, n_cat=0)
    cols = mod.column_subsets(real, (3,), seed=0)[3]
    assert len(cols) == 3 and all(c.startswith("x") for c in cols)
    with pytest.raises(ValueError, match="width 6"):
        mod.column_subsets(real, (6,), seed=0)


def test_run_seed_fits_each_aggregator_on_the_subset_only(monkeypatch):
    real = _table(n=400, n_num=3, n_cat=3, seed=1)
    monkeypatch.setattr(mod, "full_cohort", lambda ds, n, seed: real)
    seen = []
    real_auditor = mod.variant_auditor

    def spy(variant, seed):
        hif = real_auditor(variant, seed)
        fit = hif.fit

        def recorded_fit(data, calibration_data):
            seen.append((variant, tuple(data.columns), tuple(calibration_data.columns)))
            return fit(data, calibration_data=calibration_data)

        hif.fit = recorded_fit
        return hif

    monkeypatch.setattr(mod, "variant_auditor", spy)
    rows = pd.DataFrame(mod.run_seed("toy", 400, 42, (3, 6), [0.4]))
    assert len(rows) == 2 * len(mod.AGGREGATOR_VARIANTS) * len(ERROR_TYPES)
    assert {len(cols) for _, cols, _ in seen} == {3, 6}
    assert all(cols == cal for _, cols, cal in seen)
    assert set(rows["variant"]) == set(mod.AGGREGATOR_VARIANTS)
    assert rows["genuine_frr"].between(0, 1).all()

    detection, calibration = mod.summarize(rows)
    assert len(calibration) == 2 * len(mod.AGGREGATOR_VARIANTS)
    assert {"roc_auc_mean", "roc_auc_ci_low", "f1_sem"} <= set(detection.columns)
    assert len(detection) == len(rows)  # one seed: one row per cell


def test_resume_refuses_other_settings(tmp_path):
    raw = pd.DataFrame(
        {"seed": [42, 42], "rows": 2000, "width": [4, 8], "level": [0.1, 0.4]}
    )
    path = tmp_path / "raw.csv"
    mod.check_resumable(raw, 2000, (4, 8), [0.1, 0.4], path)  # same: fine
    with pytest.raises(SystemExit, match="rows/widths/levels"):
        mod.check_resumable(raw, 2000, (4, 8), [0.2], path)
    with pytest.raises(SystemExit):
        mod.check_resumable(raw, 1000, (4, 8), [0.1, 0.4], path)
