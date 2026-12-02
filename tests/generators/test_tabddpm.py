"""TabDDPMGenerator: subprocess wiring, schema handling and the real runner."""

import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from tabular_polygraph.generators import TabDDPMGenerator
from tabular_polygraph.generators.tabddpm import TABDDPM_PYTHON_ENV


def _data(n=120):
    rng = np.random.default_rng(0)
    return pd.DataFrame(
        {
            "age": rng.integers(18, 80, n),
            "income": rng.uniform(1e4, 1e5, n),
            "cat": rng.choice(["a", "b"], n),
        }
    )


@pytest.fixture
def fake_runner(monkeypatch, tmp_path):
    """Replace the out-of-process runner with an in-process fake."""
    calls = []

    def _run(self, *args):
        calls.append(args)
        if args[0] == "fit":
            Path(args[2]).write_bytes(b"model")
            return '{"fit_seconds": 0.1, "categorical": ["cat"]}\n'
        n = int(args[args.index("--n") + 1])
        train = pd.read_parquet(self._workdir / "train.parquet")
        sample = train.sample(n, replace=True, random_state=0)
        sample["age"] = sample["age"].astype(float) + 0.4  # runner returns floats
        sample.to_parquet(args[2], index=False)
        return ""

    monkeypatch.setattr(TabDDPMGenerator, "_run", _run)
    return calls


def test_fit_generate_roundtrip_restores_schema(fake_runner):
    gen = TabDDPMGenerator(epochs=7, batch_size=32, encoder="minmax", seed=3)
    real = _data()
    gen.fit(real)
    syn = gen.generate(50, seed=5)

    assert gen.fit_seconds == 0.1
    assert list(syn.columns) == ["syn_id", *real.columns]
    assert len(syn) == 50
    assert syn["age"].dtype == real["age"].dtype
    fit_args = fake_runner[0]
    assert fit_args[0] == "fit"
    assert fit_args[fit_args.index("--n-iter") + 1] == "7"
    assert fit_args[fit_args.index("--encoder") + 1] == "minmax"
    sample_args = fake_runner[1]
    assert sample_args[sample_args.index("--seed") + 1] == "5"


def test_generate_before_fit_raises():
    with pytest.raises(RuntimeError, match="not been fitted"):
        TabDDPMGenerator().generate(5)


def test_missing_environment_gives_actionable_error(monkeypatch):
    monkeypatch.delenv(TABDDPM_PYTHON_ENV, raising=False)
    gen = TabDDPMGenerator(python="/nonexistent/python")
    with pytest.raises(RuntimeError, match="setup_tabddpm_env.sh"):
        gen.fit(_data())


def test_runner_failure_surfaces_stderr(tmp_path):
    failing = tmp_path / "python"
    failing.write_text(
        f"#!{sys.executable}\nimport sys\nsys.stderr.write('boom')\nsys.exit(3)\n"
    )
    failing.chmod(0o755)
    gen = TabDDPMGenerator(python=failing)
    with pytest.raises(RuntimeError, match="boom"):
        gen.fit(_data())


@pytest.mark.slow
@pytest.mark.skipif(
    not os.environ.get(TABDDPM_PYTHON_ENV)
    or not Path(os.environ[TABDDPM_PYTHON_ENV]).exists(),
    reason="TabDDPM environment not configured",
)
def test_real_runner_models_high_cardinality_categoricals_as_categorical():
    """synthcity alone would diffuse a 15-level categorical column as a
    continuous code; the runner must declare it categorical."""
    import numpy as np

    rng = np.random.default_rng(0)
    levels = [f"L{i:02d}" for i in range(15)]
    real = pd.DataFrame(
        {
            "region": rng.choice(levels, 300),
            "small": rng.choice(["a", "b"], 300),
            "income": rng.normal(50, 10, 300),
        }
    )
    gen = TabDDPMGenerator(epochs=2, batch_size=64)
    gen.fit(real)
    assert set(gen.fit_info["categorical"]) == {"region", "small"}
    assert sorted(gen.fit_info["category_sizes"]) == [2, 15]
    assert gen.fit_info["n_numerical"] == 1
    syn = gen.generate(200, seed=1)
    assert set(syn["region"]) <= set(levels)


@pytest.mark.slow
@pytest.mark.skipif(
    not os.environ.get(TABDDPM_PYTHON_ENV)
    or not Path(os.environ[TABDDPM_PYTHON_ENV]).exists(),
    reason="TabDDPM environment not configured",
)
def test_real_runner_smoke():
    gen = TabDDPMGenerator(epochs=2, batch_size=64)
    gen.fit(_data())
    syn = gen.generate(20, seed=1)
    assert len(syn) == 20
    assert set(syn["cat"]) <= {"a", "b"}


def test_cli_factory_builds_tabddpm():
    from tabular_polygraph.cli.helpers import _create_generator_instance

    gen = _create_generator_instance("tabddpm", verbose=False, epochs=5)
    assert isinstance(gen, TabDDPMGenerator)
    assert gen._epochs == 5


def test_cli_passes_seed_to_tabddpm(monkeypatch, tmp_path):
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


def test_fit_args_carry_full_configuration():
    gen = TabDDPMGenerator(
        epochs=9,
        batch_size=64,
        encoder="robust",
        lr=1e-3,
        hidden_layers=4,
        hidden_units=1024,
        weight_decay=0.0,
        num_timesteps=100,
        seed=7,
    )
    args = gen.fit_args()
    opts = dict(zip(args[::2], args[1::2], strict=True))
    assert opts == {
        "--seed": "7",
        "--n-iter": "9",
        "--batch-size": "64",
        "--encoder": "robust",
        "--lr": "0.001",
        "--hidden-layers": "4",
        "--hidden-units": "1024",
        "--weight-decay": "0.0",
        "--num-timesteps": "100",
    }


def test_restore_schema_matches_training_columns_and_dtypes():
    real = _data(30)
    gen = TabDDPMGenerator()
    gen._record_schema(real)
    raw = real[["cat", "income", "age"]].copy()  # runner may reorder columns
    raw["age"] = raw["age"].astype(float) + 0.3
    out = gen.restore_schema(raw)
    assert list(out.columns) == list(real.columns)
    assert out["age"].dtype == real["age"].dtype
