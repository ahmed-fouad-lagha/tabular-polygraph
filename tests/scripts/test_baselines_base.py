"""Shared detector calibration and the density baselines."""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts"))

from _baselines import (  # noqa: E402
    CalibratedDetector,
    Detector,
    GMMDetector,
    IsolationForestDetector,
    LOFDetector,
    TabularEncoder,
)
from tabular_polygraph.fidelity.hif.calibration import (  # noqa: E402
    calibration_pvalues,
    frr_threshold,
)


class NormDetector(Detector):
    """Score = distance from the training mean (a fixed, exchangeable score)."""

    name = "norm"

    def fit(self, real):
        self.mean = real.to_numpy(float).mean(axis=0)
        return self

    def score(self, rows):
        return np.linalg.norm(rows.to_numpy(float) - self.mean, axis=1)


def _gauss(n, rng, shift=0.0):
    return pd.DataFrame(rng.normal(shift, 1.0, size=(n, 3)), columns=list("abc"))


def test_flag_rate_on_fresh_genuine_rows_matches_the_target():
    """Split-conformal guarantee: E[FRR] <= alpha, and close to it."""
    rng = np.random.default_rng(0)
    rates = []
    for _ in range(200):
        cal = CalibratedDetector(NormDetector()).fit(_gauss(200, rng), _gauss(199, rng))
        rates.append(cal.flags(_gauss(500, rng), target_frr=0.05).mean())
    assert 0.04 <= np.mean(rates) <= 0.05 + 1e-9


def test_shifted_rows_are_flagged():
    rng = np.random.default_rng(1)
    cal = CalibratedDetector(NormDetector()).fit(_gauss(300, rng), _gauss(300, rng))
    assert cal.flags(_gauss(200, rng, shift=4.0), 0.05).mean() > 0.95


def test_threshold_rule_is_hifs():
    rng = np.random.default_rng(2)
    cal = CalibratedDetector(NormDetector()).fit(_gauss(100, rng), _gauss(99, rng))
    rows = _gauss(300, rng, shift=0.5)
    cutoff = frr_threshold(calibration_pvalues(cal.calibration_scores), 0.1)
    np.testing.assert_array_equal(cal.flags(rows, 0.1), cal.pvalues(rows) < cutoff)


def test_uncalibrated_detector_refuses_to_flag():
    with pytest.raises(RuntimeError, match="not been calibrated"):
        CalibratedDetector(NormDetector()).flags(
            _gauss(5, np.random.default_rng(0)), 0.05
        )


def test_encoder_uses_training_statistics_only():
    real = pd.DataFrame({"x": [1.0, 2.0, 3.0, np.nan], "c": ["a", "b", "a", "b"]})
    enc = TabularEncoder().fit(real)
    out = enc.transform(pd.DataFrame({"x": [np.nan, 2.0], "c": ["zzz", "a"]}))
    # missing -> training median (2.0) -> standardised 0; unseen category -> zeros
    np.testing.assert_allclose(out[:, 0], [0.0, 0.0], atol=1e-12)
    np.testing.assert_array_equal(out[0, 1:], [0.0, 0.0])
    np.testing.assert_array_equal(out[1, 1:], [1.0, 0.0])


@pytest.mark.parametrize(
    "detector",
    [IsolationForestDetector(seed=0), LOFDetector(), GMMDetector(seed=0)],
    ids=lambda d: d.name,
)
def test_density_baselines_score_outliers_higher(detector):
    rng = np.random.default_rng(3)
    real = _gauss(400, rng).assign(cat=rng.choice(["u", "v"], 400))
    inliers = _gauss(100, rng).assign(cat=rng.choice(["u", "v"], 100))
    outliers = _gauss(100, rng, shift=5.0).assign(cat=rng.choice(["u", "v"], 100))
    detector.fit(real)
    assert np.median(detector.score(outliers)) > np.percentile(
        detector.score(inliers), 95
    )
    assert detector.attribute(inliers) is None
