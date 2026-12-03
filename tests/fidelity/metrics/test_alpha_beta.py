import numpy as np
import pandas as pd
import pytest

from tabular_polygraph.fidelity.metrics.alpha_beta import AlphaBeta, _encode


class TestAlphaPrecisionBetaRecall:
    def test_identical_data_high_scores(self):
        rng = np.random.default_rng(42)
        df = pd.DataFrame({"a": rng.normal(0, 1, 200), "b": rng.normal(5, 2, 200)})
        result = AlphaBeta().compute(df, df, df.columns.tolist())
        assert result["alpha_precision"] > 0.9
        assert result["beta_recall"] > 0.9

    def test_random_vs_structured_low_precision(self):
        rng = np.random.default_rng(42)
        real = pd.DataFrame({"a": rng.normal(0, 1, 300), "b": rng.normal(5, 2, 300)})
        syn = pd.DataFrame({"a": rng.normal(10, 5, 300), "b": rng.normal(-5, 10, 300)})
        result = AlphaBeta().compute(real, syn, real.columns.tolist())
        assert result["alpha_precision"] < 0.8

    def test_too_few_rows_raises(self):
        real = pd.DataFrame({"a": [1, 2, 3]})
        syn = pd.DataFrame({"a": [1, 2]})
        err = AlphaBeta().validate(real, syn)
        assert err is not None
        assert "Too few real rows" in err

    def test_all_scores_in_range(self):
        rng = np.random.default_rng(7)
        real = pd.DataFrame(
            {
                "x": rng.uniform(0, 10, 150),
                "y": rng.choice(["p", "q", "r"], 150),
            }
        )
        syn = real.sample(frac=1.0, random_state=0).reset_index(drop=True)
        result = AlphaBeta().compute(real, syn, real.columns.tolist())
        assert 0 <= result["alpha_precision"] <= 1
        assert 0 <= result["beta_recall"] <= 1
        assert 0 <= result["authenticity"] <= 1

    def test_encode_handles_mixed_types(self):
        real = pd.DataFrame({"a": [1, 2, 3], "b": ["x", "y", "z"]})
        syn = pd.DataFrame({"a": [4, 5, 6], "b": ["x", "y", "z"]})
        X, X_s = _encode(real, syn)
        assert X.shape == (3, 4)
        assert X_s.shape == (3, 4)
        assert X.dtype == float


def _cloud(n, seed, shift=0.0):
    rng = np.random.default_rng(seed)
    return rng.normal(size=(n, 4)) + shift


def test_beta_recall_matches_definition_on_identical_data():
    from tabular_polygraph.fidelity.metrics.alpha_beta import alpha_beta_scores

    X = _cloud(400, 0)
    alpha, beta = alpha_beta_scores(X, X.copy())
    assert alpha > 0.95 and beta > 0.95  # perfect copy covers everything


def test_beta_recall_collapses_with_mode_collapse():
    from tabular_polygraph.fidelity.metrics.alpha_beta import alpha_beta_scores

    X = _cloud(400, 1)
    _, beta = alpha_beta_scores(X, np.repeat(X[:1], len(X), axis=0))
    assert beta < 0.05  # one repeated row covers (almost) no real point


def test_beta_recall_drops_when_half_the_support_is_missing():
    from tabular_polygraph.fidelity.metrics.alpha_beta import alpha_beta_scores

    X = _cloud(600, 2)
    full = _cloud(600, 3)
    half = full[full[:, 0] > 0]
    half = half[np.random.default_rng(4).integers(0, len(half), len(X))]
    _, beta_full = alpha_beta_scores(X, full)
    _, beta_half = alpha_beta_scores(X, half)
    assert beta_half < beta_full - 0.1


def test_beta_requires_nearest_neighbour_condition():
    """A synthetic cloud displaced far from every real point covers nothing,
    even though its shape (and hence its own quantile radii) matches."""
    from tabular_polygraph.fidelity.metrics.alpha_beta import alpha_beta_scores

    X = _cloud(400, 5)
    _, beta = alpha_beta_scores(X, _cloud(400, 6, shift=50.0))
    assert beta < 0.05


def test_authenticity_hand_computed():
    from tabular_polygraph.fidelity.metrics.alpha_beta import authenticity_score

    X = np.array([[0.0], [1.0], [10.0]])  # nearest-real gaps: 1, 1, 9
    S = np.array([[0.0], [0.4], [3.0]])
    # 0.0 -> x*=0 (gap 1): d=0   -> not authentic
    # 0.4 -> x*=0 (gap 1): d=0.4 -> not authentic
    # 3.0 -> x*=1 (gap 1): d=2   -> authentic
    assert authenticity_score(X, S) == pytest.approx(1 / 3)


def test_memorising_generator_is_not_authentic():
    from tabular_polygraph.fidelity.metrics.alpha_beta import authenticity_score

    X = _cloud(400, 7)
    copy = X[np.random.default_rng(8).permutation(len(X))]
    assert authenticity_score(X, copy) == 0.0


def test_fresh_draws_are_mostly_authentic_and_far_ones_fully():
    from tabular_polygraph.fidelity.metrics.alpha_beta import authenticity_score

    X = _cloud(400, 9)
    assert authenticity_score(X, _cloud(400, 10)) > 0.4
    assert authenticity_score(X, _cloud(400, 11, shift=50.0)) == 1.0


def test_scores_stay_in_the_unit_interval_on_badly_mismatched_data():
    """The precision and recall curves rise with alpha, so the scores cannot
    go below 0 (the report contract is [0, 1]); checked on far, collapsed,
    dispersed and single-point synthetic data."""
    import numpy as np

    from tabular_polygraph.fidelity.metrics.alpha_beta import alpha_beta_scores

    rng = np.random.default_rng(0)
    real = rng.normal(size=(200, 3))
    for synthetic in (
        rng.normal(loc=15.0, size=(200, 3)),
        rng.normal(scale=0.05, size=(200, 3)),
        rng.normal(scale=30.0, size=(200, 3)),
        np.repeat(rng.normal(size=(1, 3)) * 3, 200, axis=0),
    ):
        a, b = alpha_beta_scores(real, synthetic)
        assert 0.0 <= a <= 1.0 and 0.0 <= b <= 1.0


def test_alpha_beta_uses_only_the_given_columns():
    """A column outside ``columns`` must not change the scores."""
    from tabular_polygraph.fidelity.metrics.alpha_beta import AlphaBeta

    rng = np.random.default_rng(0)
    real = pd.DataFrame({"a": rng.normal(size=300), "b": rng.normal(size=300)})
    syn = pd.DataFrame({"a": rng.normal(size=300), "b": rng.normal(size=300)})
    base = AlphaBeta(random_state=0).compute(real, syn, ["a", "b"])
    real["extra"] = rng.normal(size=300)
    syn["extra"] = rng.normal(loc=50, size=300)  # far away: would wreck coverage
    assert AlphaBeta(random_state=0).compute(real, syn, ["a", "b"]) == base
