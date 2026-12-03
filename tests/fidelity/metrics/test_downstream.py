from __future__ import annotations

import numpy as np
import pandas as pd

from tabular_polygraph.fidelity.metrics.downstream import Downstream


def test_tstr_score_classification():
    np.random.seed(42)
    n = 100
    real = pd.DataFrame(
        {
            "feature1": np.random.randn(n),
            "feature2": np.random.randn(n),
            "target": np.random.choice(["A", "B"], size=n),
        }
    )
    syn = pd.DataFrame(
        {
            "feature1": np.random.randn(n),
            "feature2": np.random.randn(n),
            "target": np.random.choice(["A", "B"], size=n),
        }
    )

    metric = Downstream(target_col="target")
    assert metric.validate(real, syn) is None
    res = metric.compute(real, syn, real.columns.tolist())
    assert "error" not in res
    assert res["task"] == "class"
    assert "tstr_score" in res
    assert "trr_score" in res
    assert "ratio" in res


def test_tstr_score_regression():
    np.random.seed(42)
    n = 100
    real = pd.DataFrame(
        {
            "feature1": np.random.randn(n),
            "feature2": np.random.randn(n),
            "target": np.random.randn(n),
        }
    )
    syn = pd.DataFrame(
        {
            "feature1": np.random.randn(n),
            "feature2": np.random.randn(n),
            "target": np.random.randn(n),
        }
    )

    metric = Downstream(target_col="target")
    assert metric.validate(real, syn) is None
    res = metric.compute(real, syn, real.columns.tolist())
    assert "error" not in res
    assert res["task"] == "reg"
    assert "tstr_score" in res
    assert "trr_score" in res


def test_tstr_score_missing_target():
    real = pd.DataFrame({"x": [1, 2, 3]})
    syn = pd.DataFrame({"x": [1, 2, 3]})
    metric = Downstream(target_col="nonexistent")
    err = metric.validate(real, syn)
    assert err is not None


def test_tstr_score_small_data_returns_error():
    np.random.seed(42)
    n = 20
    real = pd.DataFrame(
        {
            "feature1": np.random.randn(n),
            "target": np.random.choice([0, 1], size=n),
        }
    )
    syn = pd.DataFrame(
        {
            "feature1": np.random.randn(n),
            "target": np.random.choice([0, 1], size=n),
        }
    )
    metric = Downstream(target_col="target")
    assert metric.validate(real, syn) is None
    res = metric.compute(real, syn, real.columns.tolist())
    assert "error" in res


def _toy(n, seed):
    import numpy as np
    import pandas as pd

    rng = np.random.default_rng(seed)
    x = rng.normal(size=n)
    g = rng.choice(["a", "b"], n)
    y = ((x > 0) ^ (g == "a")).astype(int)
    return pd.DataFrame({"x": x, "g": g, "y": y})


def test_float_typed_synthetic_labels_match_integer_real_labels():
    """Labels 0/1 vs 0.0/1.0 must match by value, not by text."""
    from tabular_polygraph.fidelity.metrics.downstream import Downstream

    real, syn = _toy(400, 0), _toy(400, 1)
    syn["y"] = syn["y"].astype(float)
    res = Downstream(target_col="y").compute(real, syn, ["x", "g", "y"])
    assert "error" not in res, res
    assert res["tstr_score"] > 0.8


def test_holdout_makes_estimate_leakage_free():
    from tabular_polygraph.fidelity.metrics.downstream import Downstream

    real, syn, holdout = _toy(400, 2), _toy(400, 3), _toy(200, 4)
    cols = ["x", "g", "y"]
    without = Downstream(target_col="y").compute(real, syn, cols)
    with_holdout = Downstream(target_col="y", real_holdout=holdout).compute(
        real, syn, cols
    )
    assert without["leakage_free"] is False
    assert with_holdout["leakage_free"] is True
    assert 0.0 <= with_holdout["tstr_score"] <= 1.0


def test_fidelity_report_passes_holdout_through():
    from tabular_polygraph.fidelity import fidelity_report

    real, syn, holdout = _toy(400, 5), _toy(400, 6), _toy(200, 7)
    report = fidelity_report(real, syn, target_col="y", real_holdout=holdout)
    assert report["downstream"]["leakage_free"] is True


def test_holdout_with_too_few_known_labels_is_an_error():
    """Regression: rows with labels unseen in the real data were dropped
    after the size check, so TSTR could be scored on almost nothing."""
    from tabular_polygraph.fidelity.metrics.downstream import Downstream

    real, syn = _toy(400, 5), _toy(400, 6)
    holdout = _toy(200, 7)
    holdout.loc[5:, "y"] = 7  # only 5 rows keep a label the real data shows
    res = Downstream(target_col="y", real_holdout=holdout).compute(
        real, syn, ["x", "g", "y"]
    )
    assert res == {"error": "Too few test rows with labels seen in the real data"}


def test_holdout_missing_a_column_is_a_clear_error():
    import pytest

    from tabular_polygraph import fidelity_report

    real, syn = _toy(200, 8), _toy(200, 9)
    with pytest.raises(ValueError, match=r"lacks evaluated column\(s\) \['g'\]"):
        fidelity_report(
            real, syn, target_col="y", real_holdout=_toy(100, 10).drop(columns="g")
        )


def test_classes_only_in_the_internal_test_split_are_left_out(monkeypatch):
    """Without a holdout, a class whose real rows all fall in the internal test
    split cannot be learnt by the real baseline; it must not count."""
    from tabular_polygraph.fidelity.metrics import downstream

    def table(offset):
        x = np.linspace(-3, 3, 400) + offset
        y = np.where(x > 2.7, "rare", np.where(x > 0, "hi", "lo"))
        return pd.DataFrame({"x": x, "y": y})

    real, syn = table(0.0), table(0.001)
    rare = real.index[real["y"] == "rare"]

    def split(X, y, **_):
        test = rare.union(real.index[::5])
        train = real.index.difference(test)
        return X.loc[train], X.loc[test], y.loc[train], y.loc[test]

    monkeypatch.setattr(downstream, "train_test_split", split)
    res = Downstream(target_col="y").compute(real, syn, ["x", "y"])
    assert "error" not in res, res
    # Scored on "lo"/"hi" only: both models are near perfect, ratio ~1.
    assert res["trr_score"] > 0.95 and abs(res["ratio"] - 1) < 0.05
