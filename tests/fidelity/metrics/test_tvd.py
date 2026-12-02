import pandas as pd

from tabular_polygraph.fidelity.metrics.tvd import TVComplement


def test_tvd_identical_distribution_scores_100():
    real = pd.DataFrame({"c": ["A"] * 60 + ["B"] * 40})
    syn = real.copy()

    res = TVComplement().compute(real, syn, ["c"])

    assert res["column_scores"]["c"] == 1.0


def test_tvd_detects_distribution_shift():
    real = pd.DataFrame({"c": ["A"] * 70 + ["B"] * 20 + ["C"] * 10})
    syn = pd.DataFrame({"c": ["A"] * 50 + ["B"] * 30 + ["C"] * 20})

    res = TVComplement().compute(real, syn, ["c"])

    assert res["column_scores"]["c"] == 0.8


def test_tvd_ignores_nonexistent_columns():
    real = pd.DataFrame({"a": ["x", "y", "x", "y"]})
    syn = pd.DataFrame({"b": ["x", "y", "x", "y"]})

    res = TVComplement().compute(real, syn, ["a"])

    assert res["column_scores"] == {}
