"""Script 24: convergence check of the neural generators (loss, marginals,
coverage, copying)."""

import importlib.util
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

SCRIPTS = Path(__file__).resolve().parents[2] / "scripts"
sys.path.insert(0, str(SCRIPTS))
_spec = importlib.util.spec_from_file_location(
    "generator_convergence", SCRIPTS / "24_generator_convergence.py"
)
mod = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(mod)


def test_loss_series_reads_each_generators_trace():
    ctgan = pd.DataFrame(
        {
            "Epoch": [0, 1],
            "Generator Loss": [0.7, 0.6],
            "Discriminator Loss": [-0.1, -0.05],
        }
    )
    tvae = pd.DataFrame(
        {"Epoch": [0, 0, 1, 1], "Batch": [0, 1, 0, 1], "Loss": [6.0, 4.0, 3.0, 1.0]}
    )
    tabddpm = pd.DataFrame(
        {
            "step": [100, 200],
            "mloss": [1.0, 0.5],
            "gloss": [2.0, 1.0],
            "loss": [3.0, 1.5],
        }
    )
    c = mod.loss_series("ctgan", ctgan)
    assert set(c) == {"loss", "disc_loss"}
    assert c["loss"].tolist() == [0.7, 0.6] and c["disc_loss"].index.tolist() == [0, 1]
    t = mod.loss_series("tvae", tvae)["loss"]  # mean over the batches of an epoch
    assert t.tolist() == [5.0, 2.0] and t.index.tolist() == [0, 1]
    d = mod.loss_series("tabddpm", tabddpm)["loss"]
    assert d.tolist() == [3.0, 1.5] and d.index.tolist() == [100, 200]
    with pytest.raises(ValueError, match="no loss trace"):
        mod.loss_series("gaussian_copula", tabddpm)


def test_loss_settling_is_near_zero_on_a_plateau_and_negative_while_falling():
    plateau = mod.loss_settling(pd.Series(np.r_[np.linspace(5, 1, 80), np.ones(20)]))
    falling = mod.loss_settling(pd.Series(np.linspace(5, 1, 100)))
    assert plateau == {"first": 5.0, "last": 1.0, "tail_change": 0.0}
    assert falling["tail_change"] < -0.05


def test_loss_settling_is_relative_to_the_range_so_any_sign_works():
    # A GAN discriminator loss oscillating around 0 has no level to divide by.
    disc = pd.Series(np.tile([-0.1, 0.1], 50))
    assert abs(mod.loss_settling(disc)["tail_change"]) < 0.05
    assert mod.loss_settling(pd.Series(np.zeros(20)))["tail_change"] == 0.0


def test_loss_settling_needs_two_tails():
    with pytest.raises(ValueError, match="too short"):
        mod.loss_settling(pd.Series([1.0]))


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


def test_coverage_of_held_out_real_rows_is_the_reference():
    rng = np.random.default_rng(3)

    def table(n, shift=0.0):
        return pd.DataFrame(
            {
                "x": rng.normal(shift, 1, n),
                "y": rng.normal(shift, 1, n),
                "g": rng.choice(["a", "b"], n),
            }
        )

    train = table(800)
    good = mod.coverage_diagnostics(train, table(400), seed=0)
    bad = mod.coverage_diagnostics(train, table(400, shift=4.0), seed=0)
    assert good["real_beta_recall"] == bad["real_beta_recall"]  # same reference
    assert abs(good["beta_recall"] - good["real_beta_recall"]) < 0.15
    assert bad["alpha_precision"] < 0.1 and bad["beta_recall"] < 0.1


def test_coverage_with_too_few_rows_is_nan():
    tiny = pd.DataFrame({"x": np.arange(8.0), "g": ["a", "b"] * 4})
    result = mod.coverage_diagnostics(tiny, tiny, seed=0)
    assert all(np.isnan(v) for v in result.values())


@pytest.mark.parametrize(
    ("generator", "settings", "budget", "unit"),
    [
        (
            "tabddpm",
            {"steps": 400, "num_timesteps": 10, "d_layers": (16,), "dim_t": 16},
            400,
            "steps",
        ),
        ("tvae", {}, 3, "epochs"),
        ("ctgan", {}, 3, "epochs"),
    ],
)
def test_run_cell_reads_the_cached_cohort_and_its_trace(
    monkeypatch, tmp_path, generator, settings, budget, unit
):
    pytest.importorskip("torch")
    import _exp_utils

    rng = np.random.default_rng(2)
    real = pd.DataFrame({"x": rng.normal(size=120), "g": rng.choice(["a", "b"], 120)})
    monkeypatch.setattr(mod, "benchmark_cohort", lambda ds, n, seed: (real, None, 120))
    monkeypatch.setattr(_exp_utils, "SYNTH_CACHE_DIR", tmp_path)
    monkeypatch.setattr(_exp_utils, "DEFAULT_GENERATOR_EPOCHS", 3)
    monkeypatch.setitem(_exp_utils.GENERATOR_SETTINGS, generator, settings)
    row = mod.run_cell("toy", generator, 42, 120)
    assert row["generator"] == generator and row["n_train"] == 120
    assert row["budget"] == budget and row["budget_unit"] == unit
    expected = {
        "loss_tail_change",
        "mean_ks",
        "mean_tv",
        "beta_recall",
        "real_beta_recall",
        "closer_than_real",
        "fit_minutes",
    }
    assert expected <= set(row)
    assert ("disc_loss_tail_change" in row) == (generator == "ctgan")
    assert row["device"] in {"cpu", "local"} or row["device"].startswith("cuda")


def test_run_cell_names_a_missing_loss_trace(monkeypatch, tmp_path):
    rng = np.random.default_rng(4)
    real = pd.DataFrame({"x": rng.normal(size=50)})
    monkeypatch.setattr(mod, "benchmark_cohort", lambda ds, n, seed: (real, None, 50))
    monkeypatch.setattr(mod, "generate", lambda *a, **k: real)
    monkeypatch.setattr(
        mod, "cohort_cache_path", lambda *a, **k: tmp_path / "cohort.parquet"
    )
    with pytest.raises(FileNotFoundError, match="cohort.loss.csv is missing"):
        mod.run_cell("toy", "ctgan", 42, 50)
