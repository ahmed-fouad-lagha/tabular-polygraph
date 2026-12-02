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


def test_prepare_builds_exactly_the_benchmark_training_frames(monkeypatch, tmp_path):
    """Kaggle jobs are the frames script 03 fits TabDDPM on: the training
    split for utility datasets, every row otherwise."""
    import argparse

    import _exp_utils

    monkeypatch.setattr(
        mod,
        "cohort_cache_path",
        lambda train, n, seed, gen: tmp_path / f"{len(train)}_{n}_{seed}.parquet",
    )
    jobs = []
    monkeypatch.setattr(
        mod,
        "_job",
        lambda job_id, name, train, n, seed, data_dir, **meta: {
            "n_train": len(train),
            "n": n,
            **meta,
        },
    )
    monkeypatch.setattr(mod, "_write_bundle", lambda bundle, js: jobs.extend(js))

    def fake_cohort(dataset, n_rows, seed):
        if dataset in _exp_utils.UTILITY_TARGETS:
            return pd.DataFrame({"x": range(70)}), pd.DataFrame({"x": range(30)}), 100
        return pd.DataFrame({"x": range(100)}), None, 100

    monkeypatch.setattr(mod, "benchmark_cohort", fake_cohort)
    args = argparse.Namespace(
        bundle=tmp_path / "bundle", datasets=None, seeds=2, rows=100
    )
    mod.prepare(args)
    by_dataset = {j["dataset"]: j for j in jobs}
    assert set(by_dataset) == set(_exp_utils.BENCHMARK_DATASETS)
    assert len(jobs) == 2 * len(_exp_utils.BENCHMARK_DATASETS)  # no duplicate frames
    for dataset, job in by_dataset.items():
        expected = 70 if dataset in _exp_utils.UTILITY_TARGETS else 100
        assert (job["n_train"], job["n"]) == (expected, 100), dataset


def test_compare_applies_candidate_overrides(monkeypatch, tmp_path):
    import argparse

    jobs = []
    monkeypatch.setattr(mod, "_write_bundle", lambda bundle, js: jobs.extend(js))
    monkeypatch.setattr(
        mod,
        "benchmark_cohort",
        lambda ds, n, seed: (pd.DataFrame({"x": np.arange(50.0)}), None, 50),
    )
    args = argparse.Namespace(
        bundle=tmp_path / "b", datasets=["adult"], variants=None, rows=50, seed=42
    )
    mod.compare(args)
    assert [j["variant"] for j in jobs] == list(mod.CANDIDATES)
    for job in jobs:
        opts = dict(zip(job["fit_args"][::2], job["fit_args"][1::2], strict=True))
        expected = {
            **mod.GENERATOR_SETTINGS["tabddpm"],
            **mod.CANDIDATES[job["variant"]],
        }
        assert float(opts["--weight-decay"]) == expected.get("weight_decay", 1e-4)
        assert int(opts["--num-timesteps"]) == expected.get("num_timesteps", 1000)
        assert float(opts["--lr"]) == expected["lr"]
