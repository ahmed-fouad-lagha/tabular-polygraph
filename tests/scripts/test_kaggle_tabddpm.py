"""Kaggle TabDDPM tooling: the convergence diagnostic separates a diverged
sample (values clipped to the real min/max) from a converged one."""

import importlib.util
import sys
from pathlib import Path

import numpy as np
import pandas as pd

SCRIPTS = Path(__file__).resolve().parents[2] / "scripts"
sys.path.insert(0, str(SCRIPTS))
_spec = importlib.util.spec_from_file_location(
    "kaggle_tabddpm", SCRIPTS / "kaggle_tabddpm.py"
)
mod = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(mod)


def test_diagnostics_flag_a_diverged_sample():
    rng = np.random.default_rng(0)
    real = pd.DataFrame({"x": rng.normal(size=2000), "g": ["a", "b"] * 1000})
    converged = pd.DataFrame({"x": rng.normal(size=2000), "g": ["a"] * 2000})
    # Divergence: half the values explode and are clipped to the real range.
    exploded = np.where(rng.random(2000) < 0.5, 50.0, rng.normal(size=2000))
    diverged = converged.assign(x=np.clip(exploded, real["x"].min(), real["x"].max()))

    good = mod.convergence_diagnostics(real, converged)
    bad = mod.convergence_diagnostics(real, diverged)
    assert good["real_share"] == bad["real_share"] == 0.001  # 2 extremes / 2000
    assert good["share_at_min_or_max"] < 0.01 < 0.4 < bad["share_at_min_or_max"]
    assert good["mean_ks"] < 0.1 < bad["mean_ks"]


def test_diagnostics_without_continuous_columns_are_nan():
    real = pd.DataFrame({"g": ["a", "b"] * 10, "k": [0, 1] * 10})
    result = mod.convergence_diagnostics(real, real)
    assert all(np.isnan(v) for v in result.values())
