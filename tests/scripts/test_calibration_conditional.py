"""Script 29: false-rejection rate of a single audit given its calibration set."""

import importlib.util
from pathlib import Path

import numpy as np
import pandas as pd

SCRIPTS = Path(__file__).resolve().parents[2] / "scripts"
_spec = importlib.util.spec_from_file_location(
    "calibration_conditional", SCRIPTS / "29_calibration_conditional.py"
)
mod = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(mod)


def test_beta_summary_attainable_rate_and_ranges():
    s = mod.beta_summary(133, 133)
    assert s["k"] == 6 and np.isclose(s["attainable"], 6 / 134)
    assert s["beta_q025"] < s["attainable"] < s["beta_q975"]
    # the measured rate on finitely many records is more variable
    assert s["measured_q025"] <= s["beta_q025"] < s["beta_q975"] <= s["measured_q975"]


def test_too_small_a_calibration_set_flags_nothing():
    s = mod.beta_summary(10, 10)
    assert s["k"] == 0 and s["attainable"] == 0.0


def test_beta_mean_matches_a_simulation():
    rng = np.random.default_rng(0)
    n, k = 99, 5
    # conditional rate = P(U < U_(k)) for uniform scores = U_(k)
    sims = np.sort(rng.random((20000, n)), axis=1)[:, k - 1]
    assert np.isclose(sims.mean(), mod.beta_summary(n, n)["attainable"], atol=2e-3)


def test_measured_counts_seeds_inside_with_rounding_tolerance():
    s = mod.beta_summary(133, 133)
    frr = pd.Series([round(s["measured_q025"], 4), 0.05, 0.0])
    out = mod.measured(frr, s)
    assert out["n_seeds_below_range"] == 1
    assert np.isclose(out["share_seeds_in_range"], 2 / 3)
