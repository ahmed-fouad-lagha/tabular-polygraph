"""Conformal p-values, layer aggregation and FRR thresholds."""

import numpy as np
import pytest

from tabular_polygraph.fidelity.hif.calibration import (
    aggregate_validities,
    conformal_pvalues,
    frr_threshold,
)


def test_conformal_pvalues_basic():
    cal = np.array([0.0, 0.0, 1.0, 2.0])
    p = conformal_pvalues(cal, np.array([0.0, 1.5, 5.0]))
    assert p.tolist() == pytest.approx([1.0, 2 / 5, 1 / 5])


def test_conformal_pvalues_without_calibration_are_one():
    assert conformal_pvalues(np.array([]), np.array([3.0, 4.0])).tolist() == [1, 1]


@pytest.mark.parametrize(
    "method", ["geometric", "arithmetic", "harmonic", "product", "min", "vote"]
)
def test_aggregators_bounded_and_monotone(method):
    a = np.array([1.0, 0.5, 0.01])
    b = np.array([1.0, 0.5, 0.5])
    agg = aggregate_validities([a, b], method)
    assert np.all((agg >= 0) & (agg <= 1))
    assert agg[0] >= agg[2]


def test_unknown_aggregation_rejected():
    with pytest.raises(ValueError):
        aggregate_validities([np.ones(2)], "median")


def test_frr_threshold_rejects_about_target_fraction():
    rng = np.random.default_rng(0)
    cal = rng.uniform(size=10_000)
    tau = frr_threshold(cal, "geometric", 0.05)
    assert (cal < tau).mean() == pytest.approx(0.05, abs=0.002)
    assert frr_threshold(cal, "vote", 0.05) == 0.5
