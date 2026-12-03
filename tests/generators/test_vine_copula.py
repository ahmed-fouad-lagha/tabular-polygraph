import numpy as np
import pandas as pd
import pytest


def test_vine_copula_smoke():
    try:
        import pyvinecopulib  # noqa: F401
    except ImportError:
        pytest.skip("pyvinecopulib not installed")

    from tabular_polygraph.generators import VineCopulaGenerator

    df = pd.DataFrame(
        {
            "a": np.random.randn(100),
            "b": np.random.randn(100),
            "c": np.random.choice(["X", "Y"], 100),
        }
    )
    gen = VineCopulaGenerator()
    gen.fit(df)
    syn = gen.generate(10)
    assert len(syn) == 10
    assert all(col in syn.columns for col in df.columns)


def test_vine_copula_keeps_dependence():
    """The default fits the full vine: a strong correlation survives sampling
    (a truncation level of 0 would fit the independence copula)."""
    pytest.importorskip("pyvinecopulib")
    from tabular_polygraph.generators import VineCopulaGenerator

    rng = np.random.default_rng(0)
    z = rng.multivariate_normal(
        [0, 0, 0], [[1, 0.9, 0.8], [0.9, 1, 0.85], [0.8, 0.85, 1]], 1500
    )
    df = pd.DataFrame(z, columns=["a", "b", "c"])
    syn = VineCopulaGenerator(seed=0).fit(df).generate(1500, seed=1)
    assert syn["a"].corr(syn["b"], method="spearman") > 0.8
    assert syn["b"].corr(syn["c"], method="spearman") > 0.7


def test_vine_copula_refuses_truncation_zero():
    from tabular_polygraph.generators import VineCopulaGenerator

    with pytest.raises(ValueError, match="independence"):
        VineCopulaGenerator(trunc_lvl=0)
