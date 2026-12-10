"""Script 27: rank correlation of fidelity metrics with the HIF pass rate."""

import importlib.util
from pathlib import Path

import numpy as np

SCRIPTS = Path(__file__).resolve().parents[2] / "scripts"
_spec = importlib.util.spec_from_file_location(
    "fidelity_integrity_correlation",
    SCRIPTS / "27_fidelity_integrity_correlation.py",
)
mod = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(mod)


def test_rho_is_spearman():
    x = np.arange(10.0)
    assert np.isclose(mod.rho(x, x**3), 1.0)
    assert np.isclose(mod.rho(x, -x), -1.0)


def test_bootstrap_interval_brackets_a_monotone_relation():
    rng = np.random.default_rng(0)
    x = rng.random(25)
    low, high = mod.bootstrap_interval(x, x + 0.01 * rng.random(25))
    assert 0.8 < low <= high <= 1.0


def test_bootstrap_interval_is_reproducible():
    rng = np.random.default_rng(1)
    x, y = rng.random(20), rng.random(20)
    assert mod.bootstrap_interval(x, y) == mod.bootstrap_interval(x, y)
