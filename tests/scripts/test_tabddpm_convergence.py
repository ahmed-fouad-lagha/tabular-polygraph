"""Script 24: TabDDPM convergence check (loss, marginals, copying)."""

import importlib.util
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

SCRIPTS = Path(__file__).resolve().parents[2] / "scripts"
sys.path.insert(0, str(SCRIPTS))
_spec = importlib.util.spec_from_file_location(
    "tabddpm_convergence", SCRIPTS / "24_tabddpm_convergence.py"
)
mod = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(mod)


def _trace(losses):
    return pd.DataFrame({"step": np.arange(1, len(losses) + 1) * 100, "loss": losses})


def test_loss_settling_is_near_zero_on_a_plateau_and_negative_while_falling():
    plateau = mod.loss_settling(_trace(np.r_[np.linspace(5, 1, 80), np.ones(20)]))
    falling = mod.loss_settling(_trace(np.linspace(5, 1, 100)))
    assert plateau["loss_tail_change"] == 0.0
    assert falling["loss_tail_change"] < -0.1
    assert plateau["steps"] == 10_000 and plateau["loss_first"] == 5.0


def test_loss_settling_needs_two_tails():
    with pytest.raises(ValueError, match="too short"):
        mod.loss_settling(_trace([1.0]))


def test_marginals_flag_a_diverged_sample():
    rng = np.random.default_rng(0)
    real = pd.DataFrame({"x": rng.normal(size=2000), "g": ["a", "b"] * 1000})
    converged = pd.DataFrame({"x": rng.normal(size=2000), "g": ["a", "b"] * 1000})
    # Divergence: half the values explode and are clipped to the real range.
    exploded = np.where(rng.random(2000) < 0.5, 50.0, rng.normal(size=2000))
    diverged = converged.assign(
        x=np.clip(exploded, real["x"].min(), real["x"].max()), g="a"
    )
    good = mod.marginal_diagnostics(real, converged)
    bad = mod.marginal_diagnostics(real, diverged)
    assert good["real_share"] == bad["real_share"] == 0.001  # 2 extremes / 2000
    assert good["share_at_min_or_max"] < 0.01 < 0.4 < bad["share_at_min_or_max"]
    assert good["mean_ks"] < 0.1 < bad["mean_ks"]
    assert good["mean_tv"] == 0.0 and bad["mean_tv"] == 0.5


def test_marginals_without_continuous_columns():
    real = pd.DataFrame({"g": ["a", "b"] * 10, "k": [0, 1] * 10})
    result = mod.marginal_diagnostics(real, real)
    assert np.isnan(result["mean_ks"]) and result["mean_tv"] == 0.0


def test_gower_distance_by_hand():
    train = pd.DataFrame({"x": [0.0, 10.0], "g": ["a", "b"]})
    rows = pd.DataFrame({"x": [5.0, 0.0], "g": ["a", "c"]})
    # row 0: to (0, a) = (0.5 + 0) / 2; row 1: to (0, a) = (0 + 1) / 2
    np.testing.assert_allclose(mod.nearest_gower(train, rows), [0.25, 0.5])
    # each training row's closest *other* row: (1 + 1) / 2
    np.testing.assert_allclose(
        mod.nearest_gower(train, train, exclude_self=True), [1, 1]
    )
    np.testing.assert_allclose(mod.nearest_gower(train, train), [0, 0])


def test_copies_are_detected():
    rng = np.random.default_rng(1)
    train = pd.DataFrame(
        {
            "x": rng.normal(size=300),
            "y": rng.normal(size=300),
            "g": rng.choice(["a", "b"], 300),
        }
    )
    fresh = pd.DataFrame(
        {
            "x": rng.normal(size=300),
            "y": rng.normal(size=300),
            "g": rng.choice(["a", "b"], 300),
        }
    )
    copied = mod.copy_diagnostics(train, train.sample(300, random_state=0))
    honest = mod.copy_diagnostics(train, fresh)
    assert copied["exact_copy_rate"] == 1.0 and copied["closer_than_real"] == 1.0
    assert honest["exact_copy_rate"] == 0.0 and 0.3 < honest["closer_than_real"] < 0.7
    assert honest["real_duplicate_rate"] == 0.0


def test_run_dataset_reads_the_cached_cohort_and_its_trace(monkeypatch, tmp_path):
    import _exp_utils

    rng = np.random.default_rng(2)
    real = pd.DataFrame({"x": rng.normal(size=120), "g": rng.choice(["a", "b"], 120)})
    monkeypatch.setattr(mod, "benchmark_cohort", lambda ds, n, seed: (real, None, 120))
    monkeypatch.setattr(_exp_utils, "SYNTH_CACHE_DIR", tmp_path)
    monkeypatch.setitem(
        _exp_utils.GENERATOR_SETTINGS,
        "tabddpm",
        {"steps": 400, "num_timesteps": 10, "d_layers": (16,), "dim_t": 16},
    )
    pytest.importorskip("torch")
    row = mod.run_dataset("toy", 42, 120)
    assert row["steps"] == 400 and row["n_train"] == 120
    assert {
        "loss_tail_change",
        "mean_ks",
        "mean_tv",
        "closer_than_real",
        "fit_minutes",
    } <= set(row)
    assert row["device"] in {"cpu", "cuda"} or row["device"].startswith("cuda")
