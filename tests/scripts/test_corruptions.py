"""Planted corruptions (scripts/_corruptions.py)."""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts"))

import _corruptions as C  # noqa: E402

ALL = {**C.ERROR_TYPES, **C.CONTROL_TYPES}


@pytest.fixture
def data():
    rng = np.random.default_rng(0)
    n = 300
    x = rng.normal(size=n)
    real = pd.DataFrame(
        {
            "x": x,
            "y": 2 * x + rng.normal(0, 0.1, n),
            "k": rng.integers(0, 5, n),
            "g": rng.choice(["a", "b", "c"], n),
        }
    )
    syn = real.sample(frac=1, random_state=1).reset_index(drop=True)
    return real, syn


@pytest.mark.parametrize("name", list(ALL))
def test_level_zero_changes_nothing(data, name):
    real, syn = data
    out, changed = ALL[name](syn, real, 0.0, np.random.default_rng(0))
    pd.testing.assert_frame_equal(out, syn)
    assert not changed.to_numpy().any()


@pytest.mark.parametrize("name", list(ALL))
def test_changed_marks_exactly_the_differing_cells(data, name):
    real, syn = data
    out, changed = ALL[name](syn, real, 0.2, np.random.default_rng(0))
    assert changed.shape == syn.shape
    np.testing.assert_array_equal(changed.to_numpy(), (out != syn).to_numpy())
    marked = changed.any(axis=1).to_numpy()
    # at most the requested rows; a few may draw their own values back
    assert 0.8 * round(0.2 * len(syn)) <= marked.sum() <= round(0.2 * len(syn))
    pd.testing.assert_frame_equal(out[~marked], syn[~marked])


def test_a_selected_row_that_keeps_its_values_is_not_corrupted():
    syn = pd.DataFrame({"g": ["a"] * 10, "h": ["b"] * 10})
    out, changed = C.marginal_resampling(syn, syn, 0.5, np.random.default_rng(0))
    assert not changed.to_numpy().any()  # the only values to draw are its own


def test_real_shifted_rows_are_genuine_reference_rows(data):
    real, syn = data
    holdout = real.iloc[:120]
    out, changed = C.real_shifted(syn, holdout, 0.2, np.random.default_rng(0))
    marked = changed.any(axis=1)
    rows = {tuple(r) for r in holdout.itertuples(index=False)}
    assert marked.any()
    assert all(tuple(r) in rows for r in out[marked].itertuples(index=False))
    assert not out[marked].duplicated().any()  # drawn without replacement


def test_conditional_swap_changes_only_the_dependent_column(data):
    real, syn = data
    out, changed = C.conditional_swap(syn, real, 0.3, np.random.default_rng(0))
    touched = changed.any(axis=0)
    assert set(touched[touched].index) in ({"y"}, {"x"})


def test_imputation_artifact_uses_median_or_mode(data):
    real, syn = data
    out, changed = C.imputation_artifact(syn, real, 0.3, np.random.default_rng(0))
    marked = changed.any(axis=1)
    fills = {
        "x": real["x"].median(),
        "y": real["y"].median(),
        "k": round(real["k"].median()),
    }
    for col, value in fills.items():
        changed = out.loc[marked, col] != syn.loc[marked, col]
        assert np.allclose(out.loc[marked, col][changed].astype(float), value)


def test_imputation_keeps_integer_columns_integer(data):
    import warnings

    real, syn = data
    real = real.assign(k=real["k"] * 3 + 1)  # median may be fractional
    with warnings.catch_warnings():
        warnings.simplefilter("error", FutureWarning)
        out, _ = C.imputation_artifact(syn, real, 0.5, np.random.default_rng(0))
    assert pd.api.types.is_integer_dtype(out["k"])
