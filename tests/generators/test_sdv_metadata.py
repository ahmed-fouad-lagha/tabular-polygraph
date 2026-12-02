"""SDV generators learn categorical columns whatever their names."""

import numpy as np
import pandas as pd
import pytest

pytest.importorskip("sdv")

from tabular_polygraph.generators import CTGANGenerator, TVAEGenerator  # noqa: E402
from tabular_polygraph.generators.base import sdv_metadata  # noqa: E402


def _data(n=200):
    rng = np.random.default_rng(0)
    return pd.DataFrame(
        {
            "state": rng.choice(["01", "06", "48"], n),  # SDV: administrative_unit
            "city": rng.choice(["Yangon", "Mandalay"], n),  # SDV: city
            "flag": rng.choice([True, False], n),
            "income": rng.normal(50, 10, n),
        }
    )


def test_column_types_come_from_the_data_types():
    columns = sdv_metadata(_data()).to_dict()["columns"]
    assert {c: v["sdtype"] for c, v in columns.items()} == {
        "state": "categorical",
        "city": "categorical",
        "flag": "boolean",
        "income": "numerical",
    }


@pytest.mark.parametrize("generator", [CTGANGenerator, TVAEGenerator])
def test_categorical_values_are_learned_not_anonymised(generator):
    """Regression: SDV replaced 'state' and 'city' with invented values."""
    real = _data()
    syn = generator(epochs=1).fit(real).generate(100, seed=0)
    assert set(syn["state"]) <= set(real["state"])
    assert set(syn["city"]) <= set(real["city"])
