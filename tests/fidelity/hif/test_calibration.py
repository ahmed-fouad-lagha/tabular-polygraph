"""Conformal p-values, layer aggregation and FRR thresholds."""

import numpy as np
import pytest

from tabular_polygraph.fidelity.hif.calibration import (
    aggregate_validities,
    calibration_pvalues,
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


def test_calibration_pvalues_are_leave_one_out():
    cal = np.array([3.0, 1.0, 1.0, 0.0, 2.0])
    n = len(cal)
    expected = [
        (1 + sum(cal[j] >= cal[i] for j in range(n) if j != i)) / (n + 1)
        for i in range(n)
    ]
    assert calibration_pvalues(cal).tolist() == pytest.approx(expected)


def test_threshold_is_conformal_order_statistic():
    cal = np.arange(1, 40) / 40.0  # n = 39 -> k = floor(0.05 * 40) = 2
    assert frr_threshold(cal, 0.05) == pytest.approx(cal[1])


def test_too_few_calibration_rows_flags_nothing_and_warns():
    with pytest.warns(UserWarning, match="cannot support"):
        tau = frr_threshold(np.full(10, 0.5), 0.05)
    assert tau == -np.inf


def _fresh_frr(
    n_cal, method, alpha=0.05, n_layers=3, reps=3000, n_new=50, tied_layer=False, seed=0
):
    """Realised rejection rate of fresh exchangeable rows (pure pipeline)."""
    rng = np.random.default_rng(seed)
    rejected = 0
    for _ in range(reps):
        cal = rng.normal(size=(n_layers, n_cal))
        new = rng.normal(size=(n_layers, n_new))
        if tied_layer:  # rules-like layer: most rows score exactly 0
            cal[0] = np.where(rng.random(n_cal) < 0.9, 0.0, rng.exponential(size=n_cal))
            new[0] = np.where(rng.random(n_new) < 0.9, 0.0, rng.exponential(size=n_new))
        cal_v = aggregate_validities([calibration_pvalues(c) for c in cal], method)
        tau = frr_threshold(cal_v, alpha)
        new_v = aggregate_validities(
            [conformal_pvalues(c, x) for c, x in zip(cal, new, strict=True)], method
        )
        rejected += int((new_v < tau).sum())
    return rejected / (reps * n_new)


@pytest.mark.parametrize("n_cal", [19, 60, 400])
@pytest.mark.parametrize(
    "method", ["geometric", "arithmetic", "harmonic", "product", "min", "vote"]
)
def test_fresh_false_rejection_rate_at_most_target(n_cal, method):
    frr = _fresh_frr(n_cal, method, reps=1500)
    # Monte-Carlo SE is about 0.0008 here; allow 4 SE above the target.
    assert frr <= 0.05 + 0.004, frr


def test_fresh_rate_near_target_with_enough_calibration_rows():
    # Validity must not come from being uselessly conservative.
    assert 0.04 <= _fresh_frr(400, "geometric", reps=1500) <= 0.054


def test_fresh_rate_valid_with_heavily_tied_layer():
    assert _fresh_frr(100, "geometric", reps=1500, tied_layer=True) <= 0.054


@pytest.mark.parametrize("k", [1, 2, 3, 4, 5])
def test_vote_is_strict_majority_rejection(k):
    rng = np.random.default_rng(k)
    pv = [rng.uniform(size=200) for _ in range(k)]
    alpha = 0.3
    stat = aggregate_validities(pv, "vote")
    majority_rejects = (np.vstack(pv) < alpha).sum(axis=0) > k / 2
    assert np.array_equal(stat < alpha, majority_rejects)


def test_vote_reaches_target_rate():
    # The old fixed-cut vote rejected ~0.7% of genuine rows for a 5% target.
    assert 0.04 <= _fresh_frr(400, "vote", reps=1500) <= 0.054


def test_weakest_layer_breaks_ties_by_exceedance():
    from tabular_polygraph.fidelity.hif.calibration import weakest_layer

    p = np.array([[0.01, 0.01, 0.5], [0.01, 0.2, 0.01]])  # layers x rows
    z = np.array([[3.0, 9.0, 1.0], [7.0, 1.0, 2.0]])
    # row 0: tie -> layer 1 (larger exceedance); row 1: layer 0 has smaller p
    # even though layer 1 exceeds less; row 2: layer 1 smaller p.
    assert weakest_layer(p, z).tolist() == [1, 0, 1]


def test_robust_exceedance_handles_mostly_zero_layer():
    from tabular_polygraph.fidelity.hif.calibration import robust_exceedance

    cal = np.r_[np.zeros(95), np.full(5, 3.0)]  # IQR = 0
    out = robust_exceedance(cal, np.array([0.0, 3.0]))
    assert out[0] == 0.0 and out[1] > 0 and np.isfinite(out).all()


def test_calibration_pvalues_are_exactly_leave_one_out():
    """Bit-identical to counting the other rows, so a tie with a new row's
    p-value stays a tie (no one-ulp drift)."""
    from tabular_polygraph.fidelity.hif.calibration import calibration_pvalues

    s = np.random.default_rng(0).normal(size=133)
    s[:10] = s[10]  # ties
    loo = calibration_pvalues(s)
    for i in range(len(s)):
        others = np.delete(s, i)
        assert loo[i] == (1 + (others >= s[i]).sum()) / (len(s) + 1.0)
