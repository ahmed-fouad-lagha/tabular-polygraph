import numpy as np
import pandas as pd

from tabular_polygraph.fidelity.metrics.correlation import AssociationSimilarity


def test_correlation_identical_data_scores_100():
    rng = np.random.default_rng(0)
    x = rng.normal(size=200)
    real = pd.DataFrame({"a": x, "b": x + rng.normal(scale=0.05, size=200)})

    res = AssociationSimilarity().compute(real, real.copy(), ["a", "b"])

    assert res["association_similarity"] == 1.0


def test_correlation_detects_inverted_relationship():
    rng = np.random.default_rng(4)
    x = rng.normal(size=250)
    real = pd.DataFrame({"a": x, "b": x})
    syn = pd.DataFrame({"a": x, "b": -x})

    res = AssociationSimilarity().compute(real, syn, ["a", "b"])

    assert res["association_similarity"] == 0.0


def test_correlation_handles_mixed_types():
    real = pd.DataFrame(
        {
            "num": [1.0, 2.0, 3.0, 4.0, 5.0, 6.0],
            "cat": ["A", "A", "B", "B", "C", "C"],
        }
    )
    syn = pd.DataFrame(
        {
            "num": [1.0, 2.0, 3.0, 4.0, 5.0, 6.0],
            "cat": ["A", "B", "A", "C", "B", "C"],
        }
    )

    res = AssociationSimilarity().compute(real, syn, ["num", "cat"])

    assert 0.0 <= res["association_similarity"] <= 1.0
    assert isinstance(res["pairwise_deltas"], dict)


def test_correlation_ratio_ignores_unused_category_levels():
    """A categorical dtype with a level absent from the rows must not turn an
    independent pair into a perfect association."""
    from tabular_polygraph.fidelity.metrics.correlation import _correlation_ratio

    rng = np.random.default_rng(0)
    cats = pd.Categorical(rng.choice(["a", "b"], 500), categories=["a", "b", "z"])
    eta = _correlation_ratio(np.asarray(cats), rng.normal(size=500))
    eta_cat = _correlation_ratio(cats, rng.normal(size=500))
    assert eta < 0.2 and eta_cat < 0.2
