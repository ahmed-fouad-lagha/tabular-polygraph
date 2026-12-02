"""Data-SUITE (Seedat et al., 2022) in its real-data configuration."""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts"))

from _baselines.datasuite import DataSuiteDetector, conformal_quantile  # noqa: E402


def test_quantile_is_nonconformists_index():
    # floor(0.1 * (19 + 1)) - 1 = 1 -> second largest of 1..19
    assert conformal_quantile(np.arange(1, 20), 0.1) == 18
    # too few scores to reach the level: index clamps to the largest
    assert conformal_quantile(np.array([3.0, 1.0, 2.0]), 0.1) == 3.0


def _data(n, rng):
    x = rng.normal(size=n)
    return pd.DataFrame(
        {
            "x": x,
            "y": 2 * x + rng.normal(scale=0.2, size=n),
            "z": rng.normal(size=n),
            "c": np.where(x > 0, "pos", "neg"),
        }
    )


@pytest.fixture(scope="module")
def detectors():
    real = _data(600, np.random.default_rng(0))
    return {
        kind: DataSuiteDetector(score=kind, seed=0).fit(real)
        for kind in ("uncertainty", "inconsistency")
    }


def test_intervals_cover_fresh_genuine_values(detectors):
    """Split-conformal coverage: each numeric feature falls outside its
    (slightly widened) interval in at most about 10% of genuine rows."""
    det = detectors["inconsistency"]
    _, outside = det._terms(_data(2000, np.random.default_rng(1)))
    numeric = outside[:, : len(det.numeric)]
    assert numeric.mean(axis=0).max() <= 0.13


def test_inconsistency_counts_features_outside_their_interval(detectors):
    """Each feature is predicted from the PCA code of the whole row, including
    itself, so a broken value also moves its own interval: most, not all,
    broken rows leave it."""
    from sklearn.metrics import roc_auc_score

    det = detectors["inconsistency"]
    clean = _data(200, np.random.default_rng(2))
    broken = clean.assign(y=clean["y"] + 8.0)  # y far from 2x
    s_clean, s_broken = det.score(clean), det.score(broken)
    assert roc_auc_score([0] * 200 + [1] * 200, np.r_[s_clean, s_broken]) > 0.9
    assert (s_broken >= 1).mean() > 0.8
    assert np.median(s_clean) < 1
    attribution = det.attribute(broken)
    np.testing.assert_allclose(attribution.sum(axis=1), s_broken)
    assert attribution.mean().idxmax() == "y"


def test_uncertainty_is_the_mean_normalised_width(detectors):
    det = detectors["uncertainty"]
    rows = _data(50, np.random.default_rng(3))
    delta, _ = det._terms(rows)
    np.testing.assert_allclose(det.score(rows), delta.mean(axis=1))
    np.testing.assert_allclose(det.attribute(rows).sum(axis=1), det.score(rows))


def test_one_hot_features_are_attributed_to_their_column(detectors):
    det = detectors["uncertainty"]
    assert det.owner == ["x", "y", "z", "c", "c"]


def test_numeric_only_and_constant_columns():
    rng = np.random.default_rng(4)
    real = _data(200, rng).drop(columns="c").assign(k=1.0)
    det = DataSuiteDetector(score="inconsistency", seed=0).fit(real)
    out = det.score(_data(20, rng).drop(columns="c").assign(k=1.0))
    assert np.isfinite(out).all()


def test_unknown_score_is_rejected():
    with pytest.raises(ValueError, match="score must be one of"):
        DataSuiteDetector(score="delta")
