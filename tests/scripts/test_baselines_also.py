"""ALSO (Paulheim & Meusel, 2015)."""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts"))

from _baselines.also import ALSODetector  # noqa: E402


def _data(n, rng):
    x = rng.normal(size=n)
    return pd.DataFrame(
        {
            "x": x,
            "y": 2 * x + rng.normal(scale=0.1, size=n),
            "noise": rng.normal(size=n),
            "c": np.where(x > 0, "pos", "neg"),
        }
    )


@pytest.fixture(scope="module", params=["tree", "linear"])
def fitted(request):
    real = _data(400, np.random.default_rng(0))
    return ALSODetector(learner=request.param, folds=5, seed=0).fit(real)


def test_weights_follow_predictability(fitted):
    """Eq. 4: predictable attributes get weight near 1, noise weight 0."""
    w = fitted.weight
    assert w["x"] > 0.6 and w["y"] > 0.6 and w["c"] > 0.3
    assert w["noise"] == 0.0


def test_broken_dependencies_score_higher_and_are_attributed(fitted):
    rng = np.random.default_rng(1)
    clean = _data(200, rng)
    broken = clean.assign(y=-clean["y"])
    assert np.median(fitted.score(broken)) > np.percentile(fitted.score(clean), 95)
    attribution = fitted.attribute(broken)
    np.testing.assert_allclose(attribution.sum(axis=1), fitted.score(broken) ** 2)
    assert attribution["noise"].eq(0).all()  # weight 0: no influence


def test_flipped_category_is_scored_by_its_brier_error(fitted):
    clean = _data(200, np.random.default_rng(2))
    flipped = clean.assign(c=np.where(clean["c"] == "pos", "neg", "pos"))
    assert (
        fitted.attribute(flipped)["c"].mean() > 5 * fitted.attribute(clean)["c"].mean()
    )


def test_irrelevant_attributes_barely_change_the_score():
    """Section 3.2: a meaningless attribute gets weight 0, so it adds nothing
    to the score.  It is still an input to the other models, so with a
    noise-tolerant learner the ranking is preserved, not bit-identical."""
    from scipy.stats import spearmanr

    rng = np.random.default_rng(3)
    real = _data(400, rng).drop(columns="noise")
    rows = _data(100, rng).drop(columns="noise")
    base = ALSODetector(folds=5).fit(real).score(rows)
    padded = ALSODetector(folds=5).fit(real.assign(id=rng.normal(size=400)))
    assert padded.weight["id"] == 0.0
    padded_scores = padded.score(rows.assign(id=rng.normal(size=100)))
    assert spearmanr(base, padded_scores).statistic > 0.9


def test_unseen_category_counts_as_a_full_miss(fitted):
    row = _data(1, np.random.default_rng(4)).assign(c="never-seen")
    assert fitted.attribute(row).loc[0, "c"] > 0


def test_constant_and_missing_values():
    rng = np.random.default_rng(5)
    real = _data(200, rng).assign(k=1.0)
    det = ALSODetector(folds=3).fit(real)
    assert det.weight["k"] == 0.0
    rows = _data(5, rng).assign(k=1.0)
    rows.loc[0, "y"] = np.nan
    out = det.attribute(rows)
    assert out.loc[0, "y"] == 0.0 and np.isfinite(det.score(rows)).all()


def test_unknown_learner_is_rejected():
    with pytest.raises(ValueError, match="learner must be one of"):
        ALSODetector(learner="m5")


def test_attribute_known_on_fewer_rows_than_folds():
    rng = np.random.default_rng(5)
    x = rng.normal(size=60)
    real = pd.DataFrame({"x": x, "y": 2 * x + rng.normal(scale=0.1, size=60)})
    real.loc[6:, "y"] = np.nan  # y known on 6 rows, fewer than the 10 folds
    det = ALSODetector(seed=0).fit(real)
    assert np.isfinite(det.score(real)).all()
