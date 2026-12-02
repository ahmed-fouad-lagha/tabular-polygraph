"""align_to_reference: synthetic representation follows the real data."""

import numpy as np
import pandas as pd
import pytest

from tabular_polygraph._utils import align_to_reference


def test_fixed_width_codes_restored_from_integers_and_floats():
    real = pd.DataFrame({"state": ["01", "06", "48"]})
    syn = pd.DataFrame({"state": [1, 6.0, np.nan]})
    out = align_to_reference(real, syn)
    assert out["state"].iloc[:2].tolist() == ["01", "06"]
    assert pd.isna(out["state"].iloc[2])


def test_variable_width_codes_are_not_padded():
    real = pd.DataFrame({"code": ["1", "10", "7"]})
    syn = pd.DataFrame({"code": [1, 10.0, 7]})
    assert align_to_reference(real, syn)["code"].tolist() == ["1", "10", "7"]


def test_non_code_categories_become_strings():
    real = pd.DataFrame({"g": ["a", "b"]})
    syn = pd.DataFrame({"g": ["a", 3]})
    assert align_to_reference(real, syn)["g"].tolist() == ["a", "3"]


def test_numeric_text_is_parsed_and_bad_values_warn():
    real = pd.DataFrame({"x": [1.0, 2.0]})
    syn = pd.DataFrame({"x": ["1.5", "oops"]})
    with pytest.warns(UserWarning, match="not numeric"):
        out = align_to_reference(real, syn)
    assert out["x"].iloc[0] == 1.5 and pd.isna(out["x"].iloc[1])


def test_untouched_when_representations_already_match():
    real = pd.DataFrame({"x": [1, 2], "g": ["a", "b"], "f": [True, False]})
    syn = real.copy()
    pd.testing.assert_frame_equal(align_to_reference(real, syn), syn, check_dtype=False)


def test_tv_complement_survives_csv_round_trip(tmp_path):
    """Regression: codes '06' read back from CSV as 6 gave TV complement 0."""
    from tabular_polygraph.fidelity import fidelity_report

    rng = np.random.default_rng(0)
    real = pd.DataFrame(
        {
            "state": rng.choice(["01", "06", "48"], 300),
            "x": rng.normal(size=300),
        }
    )
    path = tmp_path / "syn.csv"
    real.sample(frac=1, random_state=1).to_csv(path, index=False)
    syn = pd.read_csv(path)  # state is now int64
    assert pd.api.types.is_integer_dtype(syn["state"])
    report = fidelity_report(real, syn, include_downstream=False)
    assert report["summary"]["tv_complement"] > 0.95
