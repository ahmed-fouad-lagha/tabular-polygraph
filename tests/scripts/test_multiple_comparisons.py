"""Script 15: paired statistics and multiple-comparison corrections."""

import importlib.util
from pathlib import Path

import numpy as np

SCRIPTS = Path(__file__).resolve().parents[2] / "scripts"
_spec = importlib.util.spec_from_file_location(
    "multiple_comparisons", SCRIPTS / "15_multiple_comparisons.py"
)
mod = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(mod)


def test_holm_adjusted_p_values():
    p = np.array([0.04, 0.01, 0.03, 0.005])
    # sorted: 0.005*4, 0.01*3, 0.03*2, 0.04*1 -> 0.02, 0.03, 0.06, 0.06 (monotone)
    assert np.allclose(mod.holm(p), [0.06, 0.03, 0.06, 0.02])


def test_holm_is_never_more_conservative_than_bonferroni():
    p = np.random.default_rng(0).random(15) / 10
    assert np.all(mod.holm(p) <= np.minimum(1.0, 15 * p) + 1e-12)


def test_t_statistic_has_the_sign_of_the_difference():
    full = np.array([0.5, 0.6, 0.55, 0.58])
    hif = full + np.array([0.1, 0.12, 0.08, 0.11])
    out = mod.paired_statistics(full, hif)
    assert out["delta"] > 0 and out["t_stat"] > 0 and out["cohens_d"] > 0
