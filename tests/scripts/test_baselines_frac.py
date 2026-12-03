"""FRaC (Noto et al., 2012): error models and the normalised surprisal."""

import math
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts"))

from _baselines.frac import (  # noqa: E402
    EPSILON,
    ConfusionMatrix,
    FRaCDetector,
    SmoothedHistogram,
    nominal_entropy,
    smooth,
)


def test_smoothing_preserves_mass_and_spreads_one_bin():
    mass = np.zeros(9)
    mass[4] = 1.0
    out = smooth(mass)
    assert out.sum() == pytest.approx(1.0)
    # Neighbouring bins get Phi(1.5) - Phi(0.5) of a unit Gaussian centred on
    # the source bin, renormalised over the 9 bins (truncated kernel).
    from scipy.stats import norm

    inside = norm.cdf(4.5) - norm.cdf(-4.5)
    assert out[5] == pytest.approx((norm.cdf(1.5) - norm.cdf(0.5)) / inside, rel=1e-9)
    assert out[4] == pytest.approx((norm.cdf(0.5) - norm.cdf(-0.5)) / inside, rel=1e-9)
    assert out[3] == pytest.approx(out[5])


def test_histogram_bins_padding_and_floor():
    sample = np.linspace(0.0, 1.0, 100)
    h = SmoothedHistogram(sample, 0.0, 1.0)
    assert h.bins == 3 * math.isqrt(100)  # 30
    assert h.low == pytest.approx(-1.001) and h.high == pytest.approx(2.001)
    assert h.mass.sum() == pytest.approx(1.0)
    inside, far = h(np.array([0.5])), h(np.array([50.0]))
    assert inside[0] > 0.01
    assert far[0] == EPSILON  # outside the padded range


def test_confusion_matrix_uses_a_pseudocount_per_cell():
    values = ["a", "b"]
    cm = ConfusionMatrix(
        values, observed=np.array(["a", "a", "b"]), predicted=np.array(["a", "a", "a"])
    )
    # predicted a: counts a=2+1, b=1+1 -> 3/5, 2/5; predicted b: 1/2, 1/2.
    np.testing.assert_allclose(
        cm(np.array(["a", "b", "a"]), np.array(["a", "a", "b"])), [0.6, 0.4, 0.5]
    )
    assert cm(np.array(["zzz"]), np.array(["a"]))[0] == 0.0  # unseen category


def test_nominal_entropy_adds_one_per_category():
    # counts a=3, b=0 -> (4, 1)/5
    expected = -(0.8 * math.log2(0.8) + 0.2 * math.log2(0.2))
    assert nominal_entropy(["a", "b"], pd.Series(["a"] * 3)) == pytest.approx(expected)


def _dependent(n, rng):
    x = rng.normal(size=n)
    return pd.DataFrame(
        {
            "x": x,
            "y": 2 * x + rng.normal(scale=0.1, size=n),
            "noise": rng.normal(size=n),
            "c": np.where(x > 0, "pos", "neg"),
        }
    )


@pytest.fixture(scope="module")
def fitted():
    rng = np.random.default_rng(0)
    return FRaCDetector(folds=5, seed=0).fit(_dependent(300, rng))


def test_broken_dependencies_score_higher(fitted):
    rng = np.random.default_rng(1)
    clean = _dependent(100, rng)
    broken = clean.copy()
    broken["y"] = -broken["y"]  # breaks y = 2x
    flipped = clean.copy()
    flipped["c"] = np.where(flipped["c"] == "pos", "neg", "pos")  # breaks c = sign(x)
    s_clean = fitted.score(clean)
    assert np.median(fitted.score(broken)) > np.percentile(s_clean, 95)
    assert np.median(fitted.score(flipped)) > np.percentile(s_clean, 95)


def test_attribution_decomposes_the_score_and_points_at_the_target(fitted):
    rng = np.random.default_rng(2)
    rows = _dependent(50, rng)
    rows["y"] = -rows["y"]
    attribution = fitted.attribute(rows)
    np.testing.assert_allclose(attribution.sum(axis=1), fitted.score(rows))
    # y is the column whose value is implausible given the others.
    assert (attribution["y"] > attribution["noise"]).mean() > 0.9


def test_predictable_columns_score_below_zero_on_genuine_rows(fitted):
    """Entropy normalisation: a well-predicted column is less surprising than
    its marginal, an unpredictable one contributes about 0 (paper, Sec. 3.3)."""
    attribution = fitted.attribute(_dependent(200, np.random.default_rng(3)))
    assert attribution["y"].mean() < -1.0
    assert abs(attribution["noise"].mean()) < abs(attribution["y"].mean())


def test_missing_values_contribute_nothing(fitted):
    row = _dependent(1, np.random.default_rng(4))
    row.loc[0, "y"] = np.nan
    assert fitted.attribute(row).loc[0, "y"] == 0.0


def test_unseen_category_is_maximally_surprising_but_finite(fitted):
    row = _dependent(1, np.random.default_rng(5)).assign(c="never-seen")
    value = fitted.attribute(row).loc[0, "c"]
    assert np.isfinite(value) and value > 3 * 300  # three learners x ~329 bits


def test_types_drop_constant_and_id_columns_and_binary_numerics_are_nominal():
    rng = np.random.default_rng(6)
    data = _dependent(60, rng).assign(
        const=1.0, uid=[f"id{i}" for i in range(60)], flag=rng.integers(0, 2, 60)
    )
    det = FRaCDetector(learners=("tree",), folds=3).fit(data)
    assert "const" not in det.features and "uid" not in det.features
    assert det.nominal["flag"] == [0, 1]
    assert det.attribute(data.head(5))[["const", "uid"]].eq(0).all().all()


def test_unknown_learner_is_rejected():
    with pytest.raises(ValueError, match="unknown learners"):
        FRaCDetector(learners=("svm_linear", "knn"))


def test_scores_do_not_depend_on_the_dtype_of_a_nominal_column():
    """A generator may return 0.0/1.0 for an integer 0/1 column."""
    rng = np.random.default_rng(3)
    b = rng.integers(0, 2, 300)
    real = pd.DataFrame(
        {
            "x": b * 2.0 + rng.normal(scale=0.3, size=300),
            "b": b,
            "y": rng.normal(size=300),
        }
    )
    det = FRaCDetector(learners=("tree",), seed=0).fit(real)
    rows = real.head(50)
    as_float = rows.assign(b=rows["b"].astype(float))
    np.testing.assert_allclose(det.score(as_float), det.score(rows))
