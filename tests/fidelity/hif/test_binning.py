import numpy as np
import pandas as pd

from tabular_polygraph.fidelity.hif.binning import apply_binning, fit_binning


def test_adaptive_binning():
    df = pd.DataFrame(
        {
            "a": [1] * 10,
            "b": [1, 2, 3, 4, 5, 6, 7, 8, 9, 10],
            "c": ["x", "y"] * 5,
        }
    )
    edges = fit_binning(df, ["a", "b"])
    binned = apply_binning(df, ["a", "b"], edges)
    assert binned["a"].iloc[0] == "bin_1"
    assert "bin_" in str(binned["b"].iloc[0])


def test_adaptive_binning_constant():
    df = pd.DataFrame({"a": [1, 1, 1, 1, 1]})
    edges = fit_binning(df, ["a"])
    binned = apply_binning(df, ["a"], edges)
    assert (binned["a"] == "bin_1").all()


def test_binning_consistency():
    np.random.seed(42)
    real = pd.DataFrame({"x": np.random.normal(0, 1, 500)})
    syn = pd.DataFrame({"x": np.random.normal(0.5, 1.2, 500)})

    edges = fit_binning(real, ["x"])
    real_binned = apply_binning(real, ["x"], edges)
    syn_binned = apply_binning(syn, ["x"], edges)

    real_labels = set(real_binned["x"].unique())
    syn_labels = set(syn_binned["x"].unique())
    assert syn_labels.issubset(real_labels), (
        f"Synthetic has unexpected labels: {syn_labels - real_labels}"
    )


def test_binning_cross_distribution():
    np.random.seed(7)
    real = pd.DataFrame({"x": np.random.normal(0, 1, 1000)})
    syn = pd.DataFrame({"x": np.random.exponential(2, 1000)})

    edges = fit_binning(real, ["x"])
    real_binned = apply_binning(real, ["x"], edges)
    syn_binned = apply_binning(syn, ["x"], edges)

    assert real_binned["x"].str.startswith("bin_").all()
    assert syn_binned["x"].str.startswith("bin_").all()
    real_bins = sorted(set(real_binned["x"]))
    assert real_bins == [f"bin_{i}" for i in range(len(real_bins))]


def test_binning_labels_depend_only_on_fitted_edges():
    real = pd.DataFrame({"code": [5] * 999 + [7]})
    edges = fit_binning(real, ["code"])
    full = apply_binning(real, ["code"], edges)
    constant_subset = apply_binning(real.iloc[:100], ["code"], edges)
    assert set(full["code"]) == {"bin_5", "bin_7"}
    assert set(constant_subset["code"]) == {"bin_5"}


def test_discrete_labels_do_not_depend_on_dtype():
    real = pd.DataFrame({"q": [1, 2, 3, 2, 1]})
    edges = fit_binning(real, ["q"])
    as_int = apply_binning(real, ["q"], edges)["q"]
    as_float = apply_binning(real.astype(float), ["q"], edges)["q"]
    assert (
        as_int.tolist()
        == as_float.tolist()
        == ["bin_1", "bin_2", "bin_3", "bin_2", "bin_1"]
    )
    half = apply_binning(pd.DataFrame({"q": [1.5]}), ["q"], edges)["q"]
    assert half.tolist() == ["bin_1.5"]


def test_float_copy_of_integer_column_is_not_flagged():
    import numpy as np

    from tabular_polygraph.fidelity.hif import hif_score

    rng = np.random.default_rng(0)
    n = 1000
    g = rng.choice(["a", "b"], n)
    real = pd.DataFrame({"g": g, "qty": np.where(g == "a", 1, rng.integers(2, 6, n))})
    as_float = real.astype({"qty": float})
    same = hif_score(real.iloc[:700], real.iloc[700:], random_state=0)
    cast = hif_score(real.iloc[:700], as_float.iloc[700:], random_state=0)
    assert np.array_equal(same["row_flags"], cast["row_flags"])


def test_binned_columns_are_text_even_when_every_value_is_missing():
    import numpy as np
    import pandas as pd

    from tabular_polygraph.fidelity.hif.binning import apply_binning, fit_binning

    real = pd.DataFrame({"x": np.linspace(0, 1, 200), "g": ["a", "b"] * 100})
    edges = fit_binning(real, ["x", "g"])
    out = apply_binning(
        pd.DataFrame({"x": [np.nan] * 3, "g": [None] * 3}), ["x", "g"], edges
    )
    assert all(pd.api.types.is_object_dtype(t) for t in out.dtypes)
    assert out.isna().all().all()
