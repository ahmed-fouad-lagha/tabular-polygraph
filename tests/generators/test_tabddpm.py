"""TabDDPMGenerator: data handling, training loop, seeding and CLI wiring.

Model numerics are checked against the reference implementation (TabSyn's
TabDDPM baseline) in test_tabddpm_parity.py.
"""

import numpy as np
import pandas as pd
import pytest

torch = pytest.importorskip("torch")

from tabular_polygraph.generators import TabDDPMGenerator  # noqa: E402

# Fully specified, so the tests do not depend on the default hyperparameters.
TINY = {
    "steps": 20,
    "num_timesteps": 10,
    "d_layers": (16,),
    "dim_t": 16,
    "lr": 2e-3,
}


def _data(n=120):
    rng = np.random.default_rng(0)
    return pd.DataFrame(
        {
            "age": rng.integers(18, 80, n),
            "income": rng.uniform(1e4, 1e5, n),
            "rooms": rng.choice([1, 2, 4, 8], n),
            "owner": rng.choice([True, False], n),
            "cat": rng.choice(["a", "b"], n),
        }
    )


@pytest.fixture(scope="module")
def fitted():
    gen = TabDDPMGenerator(seed=3, **TINY).fit(_data())
    return gen, gen.generate(200, seed=1).drop(columns="syn_id")


def test_schema_dtypes_and_domains_are_restored(fitted):
    gen, syn = fitted
    real = _data()
    assert syn.columns.tolist() == real.columns.tolist()
    assert (syn.dtypes == real.dtypes).all()
    assert set(syn["cat"]) <= {"a", "b"}
    assert set(syn["owner"]) <= {True, False}
    for col in ("age", "income"):
        assert syn[col].between(real[col].min(), real[col].max()).all()


def test_column_types_are_declared_not_inferred():
    """A 15-level string column is categorical (multinomial diffusion), as in
    the original TabDDPM; synthcity alone treated > 10 levels as continuous."""
    rng = np.random.default_rng(0)
    levels = [f"L{i:02d}" for i in range(15)]
    real = pd.DataFrame(
        {
            "region": rng.choice(levels, 300),
            "small": rng.choice(["a", "b"], 300),
            "income": rng.normal(50, 10, 300),
        }
    )
    gen = TabDDPMGenerator(**TINY).fit(real)
    assert gen.fit_info["categorical"] == ["region", "small"]
    assert gen.fit_info["category_sizes"] == [15, 2]
    assert gen.fit_info["n_numerical"] == 1
    assert set(gen.generate(100, seed=1)["region"]) <= set(levels)


def test_low_cardinality_integer_columns_snap_to_training_values(fitted):
    """round_columns of the original: <= 32 integer values -> nearest value."""
    gen, syn = fitted
    assert set(syn["rooms"]) <= {1, 2, 4, 8}
    assert "rooms" in gen._round_values and "age" not in gen._round_values


def test_training_runs_the_step_budget_and_logs_losses():
    gen = TabDDPMGenerator(**{**TINY, "steps": 250}, batch_size=32).fit(_data())
    assert gen.loss_values["step"].tolist() == [100, 200, 250]  # ends at steps
    assert np.isfinite(gen.loss_values[["mloss", "gloss"]].to_numpy()).all()
    short = TabDDPMGenerator(**{**TINY, "steps": 30}).fit(_data())
    assert short.loss_values["step"].tolist() == [30]


def test_verbose_prints_progress(capsys):
    TabDDPMGenerator(**TINY, verbose=True).fit(_data())
    assert "TabDDPM step 20/20: loss" in capsys.readouterr().out
    TabDDPMGenerator(**TINY).fit(_data())
    assert capsys.readouterr().out == ""


def test_defaults_are_the_recommended_configuration():
    from tabular_polygraph.generators.tabddpm import DEFAULT_HYPERPARAMETERS

    assert DEFAULT_HYPERPARAMETERS == {
        "steps": 30_000,
        "batch_size": 4096,
        "lr": 0.0003442062504112041,
        "weight_decay": 0.0,
        "num_timesteps": 100,
        "d_layers": (512, 128),
        "dim_t": 128,
    }
    gen = TabDDPMGenerator()
    assert {
        "steps": gen._steps,
        "batch_size": gen._batch_size,
        "lr": gen._lr,
        "weight_decay": gen._weight_decay,
        "num_timesteps": gen._num_timesteps,
        "d_layers": gen._d_layers,
        "dim_t": gen._dim_t,
    } == DEFAULT_HYPERPARAMETERS


def test_defaults_match_the_authors_abalone_file():
    """Checked against the authors' repository when it is in .references."""
    from pathlib import Path

    import tomllib

    from tabular_polygraph.generators.tabddpm import DEFAULT_HYPERPARAMETERS

    path = (
        Path(__file__).parents[2]
        / ".references/tab-ddpm/exp/abalone/ddpm_cb_best/config.toml"
    )
    if not path.exists():
        pytest.skip("authors' repository not cloned")
    config = tomllib.loads(path.read_text())
    train = config["train"]["main"]
    assert config["train"]["T"]["normalization"] == "quantile"
    assert config["model_params"]["is_y_cond"] is False
    assert config["diffusion_params"]["gaussian_loss_type"] == "mse"
    assert {
        "steps": train["steps"],
        "batch_size": train["batch_size"],
        "lr": train["lr"],
        "weight_decay": train["weight_decay"],
        "num_timesteps": config["diffusion_params"]["num_timesteps"],
        "d_layers": tuple(config["model_params"]["rtdl_params"]["d_layers"]),
        "dim_t": 128,  # MLPDiffusion's default; the file does not set it
    } == DEFAULT_HYPERPARAMETERS


def test_denoiser_has_the_requested_layer_widths():
    gen = TabDDPMGenerator(**{**TINY, "steps": 1, "d_layers": (8, 12, 12, 8)})
    gen.fit(_data())
    widths = [
        m.out_features
        for m in gen._model.denoise_fn.model
        if hasattr(m, "out_features")
    ]
    assert widths[:-1] == [8, 12, 12, 8]


def test_batch_larger_than_the_table_is_the_whole_table(monkeypatch):
    """As the reference's loader: batch 4096 on 120 rows -> one full batch per step."""
    from tabular_polygraph.generators.tabddpm.model import GaussianMultinomialDiffusion

    sizes = []
    original = GaussianMultinomialDiffusion.mixed_loss

    def record(self, x):
        sizes.append(len(x))
        return original(self, x)

    monkeypatch.setattr(GaussianMultinomialDiffusion, "mixed_loss", record)
    TabDDPMGenerator(**{**TINY, "steps": 3}, batch_size=4096).fit(_data())
    assert sizes == [120, 120, 120]


def test_learning_rate_decays_linearly_to_zero(monkeypatch):
    seen = []
    original = torch.optim.AdamW.step

    def record(self, *args, **kwargs):
        seen.append(self.param_groups[0]["lr"])
        return original(self, *args, **kwargs)

    monkeypatch.setattr(torch.optim.AdamW, "step", record)
    TabDDPMGenerator(**{**TINY, "steps": 10, "lr": 1e-3}).fit(_data())
    np.testing.assert_allclose(
        seen, [1e-3 * (1 - max(s - 1, 0) / 10) for s in range(10)]
    )


def test_seeded_and_leaves_global_rng_untouched():
    torch.manual_seed(123)
    expected = torch.rand(1).item()
    torch.manual_seed(123)
    a = TabDDPMGenerator(seed=5, **TINY).fit(_data()).generate(50, seed=2)
    assert torch.rand(1).item() == expected
    b = TabDDPMGenerator(seed=5, **TINY).fit(_data()).generate(50, seed=2)
    c = TabDDPMGenerator(seed=6, **TINY).fit(_data()).generate(50, seed=2)
    assert a.drop(columns="syn_id").equals(b.drop(columns="syn_id"))
    assert not a.drop(columns="syn_id").equals(c.drop(columns="syn_id"))


def test_missing_values_are_rejected():
    data = _data()
    data.loc[0, "income"] = np.nan
    with pytest.raises(ValueError, match="missing values"):
        TabDDPMGenerator(**TINY).fit(data)


def test_epochs_is_not_a_tabddpm_argument():
    with pytest.raises(TypeError):
        TabDDPMGenerator(epochs=5)


def test_generate_before_fit_raises():
    with pytest.raises(RuntimeError, match="not been fitted"):
        TabDDPMGenerator().generate(5)


def test_filters_select_rows(fitted):
    gen, _ = fitted
    syn = gen.generate(20, filters={"cat": ["a"]}, seed=4)
    assert len(syn) == 20 and set(syn["cat"]) == {"a"}


def test_filters_that_match_too_few_rows_warn(fitted):
    gen, _ = fitted
    with pytest.warns(UserWarning, match="filters yielded only 0"):
        syn = gen.generate(20, filters={"cat": ["zzz"]}, seed=4)
    assert syn.empty


def test_unseeded_generate_draws_a_fresh_sample(fitted):
    gen, _ = fitted
    a, b = (gen.generate(50).drop(columns="syn_id") for _ in range(2))
    assert not a.equals(b)
    c, d = (gen.generate(50, seed=7).drop(columns="syn_id") for _ in range(2))
    pd.testing.assert_frame_equal(c, d)


def test_cli_factory_builds_tabddpm():
    from tabular_polygraph.cli.helpers import _create_generator_instance

    gen = _create_generator_instance("tabddpm", verbose=False, steps=5)
    assert isinstance(gen, TabDDPMGenerator)
    assert gen._steps == 5


def test_cli_passes_seed_and_rejects_epochs(monkeypatch, tmp_path):
    from tabular_polygraph.cli import generate as gen_cli
    from tabular_polygraph.cli import helpers

    captured = {}

    class _Dummy:
        def fit(self, df):
            return self

    def fake_factory(generator_type, **kwargs):
        captured.update(generator_type=generator_type, **kwargs)
        return _Dummy()

    monkeypatch.setattr(helpers, "_create_generator_instance", fake_factory)
    data = tmp_path / "d.csv"
    _data(50).to_csv(data, index=False)
    gen_cli._fit_custom_input_generator(
        str(data), [], generator_type="tabddpm", seed=123
    )
    assert captured["generator_type"] == "tabddpm"
    assert captured["seed"] == 123
    assert "epochs" not in captured
    with pytest.raises(SystemExit, match="--epochs applies to CTGAN and TVAE"):
        gen_cli._fit_custom_input_generator(
            str(data), [], generator_type="tabddpm", seed=1, epochs=5
        )
