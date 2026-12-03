"""Regression tests for leakage-free experiment helpers."""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

SCRIPTS_DIR = Path(__file__).resolve().parents[1] / "scripts"
sys.path.insert(0, str(SCRIPTS_DIR))

from _exp_utils import (  # noqa: E402
    seed_summary,
    split_real_for_utility,
    utility_metrics_on_holdout,
)


def _load_leakage_free_runner():
    script = SCRIPTS_DIR / "19_leakage_free_utility.py"
    spec = importlib.util.spec_from_file_location("leakage_free_utility", script)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_utility_metrics_on_holdout_handles_numeric_target() -> None:
    train = pd.DataFrame(
        {
            "feature": [0.0, 1.0, 2.0, 3.0] * 4,
            "segment": ["a", "a", "b", "b"] * 4,
            "target": [0.0, 1.0, 2.0, 3.0] * 4,
        }
    )
    test = pd.DataFrame(
        {
            "feature": [0.0, 1.0, 2.0, 3.0],
            "segment": ["a", "a", "b", "unseen"],
            "target": [0.0, 1.0, 2.0, 3.0],
        }
    )

    result = utility_metrics_on_holdout(train, train.copy(), test, "target")

    assert 0.0 <= result["f1"] <= 1.0
    assert 0.0 <= result["accuracy"] <= 1.0


def test_split_real_for_utility_is_disjoint_and_stratifies_discrete_targets() -> None:
    real = pd.DataFrame(
        {"row_id": range(20), "feature": range(20), "target": [0, 1] * 10}
    )

    train, test = split_real_for_utility(real, "target", seed=42, test_size=0.30)

    assert len(train) == 14
    assert len(test) == 6
    assert set(train["row_id"]).isdisjoint(set(test["row_id"]))
    assert test["target"].value_counts().to_dict() == {0: 3, 1: 3}


def test_utility_metrics_on_holdout_handles_categorical_target() -> None:
    train = pd.DataFrame(
        {
            "feature": [0.0, 1.0, 2.0, 3.0] * 4,
            "target": ["low", "low", "high", "high"] * 4,
        }
    )
    test = pd.DataFrame(
        {"feature": [0.0, 1.0, 2.0, 3.0], "target": ["low", "low", "high", "high"]}
    )

    result = utility_metrics_on_holdout(train, train.copy(), test, "target")

    assert 0.0 <= result["f1"] <= 1.0
    assert 0.0 <= result["accuracy"] <= 1.0


def test_utility_metrics_on_holdout_rejects_missing_target() -> None:
    frame = pd.DataFrame({"feature": range(12), "target": [0, 1] * 6})

    result = utility_metrics_on_holdout(
        frame, frame.drop(columns="target"), frame, "target"
    )

    assert np.isnan(result["f1"])
    assert np.isnan(result["accuracy"])


def test_leakage_free_runner_never_passes_test_rows_to_fitters(
    tmp_path, monkeypatch
) -> None:
    import _exp_utils

    runner = _load_leakage_free_runner()
    real = pd.DataFrame(
        {
            "row_id": range(20),
            "feature": range(20),
            "target": [0, 1] * 10,
        }
    )
    calls: dict[str, object] = {}

    def fake_load_real(dataset_id: str, n: int, seed: int) -> pd.DataFrame:
        calls["load_count"] = int(calls.get("load_count", 0)) + 1
        assert (dataset_id, n, seed) == ("toy", 20, 42)
        return real.copy()

    def fake_generate(train: pd.DataFrame, n: int, seed: int, generator: str):
        calls["generator_rows"] = set(train["row_id"])
        assert len(train) == 14
        assert n == 20
        assert seed == 42
        assert generator == "gaussian_copula"
        return train.sample(n=n, replace=True, random_state=seed).reset_index(drop=True)

    def fake_audit(train: pd.DataFrame, synthetic: pd.DataFrame, seed: int) -> dict:
        calls["auditor_rows"] = set(train["row_id"])
        assert set(train["row_id"]) == calls["generator_rows"]
        return {
            "row_penalties": np.zeros(len(synthetic)),
            "row_flags": np.zeros(len(synthetic), dtype=bool),
            "hif_score": 1.0,
            "violation_rate": 0.0,
        }

    def fake_utility(
        train: pd.DataFrame,
        synthetic: pd.DataFrame,
        test: pd.DataFrame,
        target: str,
        seed: int,
    ) -> dict:
        calls["utility_train_rows"] = set(train["row_id"])
        calls["utility_test_rows"] = set(test["row_id"])
        assert set(train["row_id"]).isdisjoint(set(test["row_id"]))
        assert len(test) == 6
        assert target == "target"
        assert seed == 42
        return {"f1": 0.5, "accuracy": 0.5}

    monkeypatch.setattr(_exp_utils, "load_real", fake_load_real)
    runner.generate = fake_generate
    runner.audit_hif = fake_audit
    runner.utility_metrics_on_holdout = fake_utility

    def fake_rule_mask(train: pd.DataFrame, synthetic: pd.DataFrame):
        calls["rule_rows"] = set(train["row_id"])
        return np.zeros(len(synthetic))

    runner.rule_mask = fake_rule_mask

    def fake_random(train, synthetic, test, target, keep, seed):
        calls.setdefault("random_keep", []).append(keep)
        calls["random_train_rows"] = set(train["row_id"])
        return 0.4

    runner.random_filter_utility = fake_random
    raw_path, summary_path = runner.run_experiment(
        dataset_id="toy",
        target="target",
        generator_type="gaussian_copula",
        n_rows=20,
        n_seeds=1,
        test_size=0.30,
        output_dir=tmp_path,
    )

    assert calls["generator_rows"] == calls["auditor_rows"]
    assert calls["generator_rows"] == calls["utility_train_rows"]
    assert calls["generator_rows"] == calls["rule_rows"]  # rules: train rows only
    assert calls["rule_rows"].isdisjoint(calls["utility_test_rows"])
    assert calls["random_train_rows"] == calls["generator_rows"]
    assert calls["random_keep"] == [20, 20]  # nothing flagged: both keep all rows
    summary = pd.read_csv(summary_path)
    assert set(summary["filter"]) == {"hif", "rules"}
    np.testing.assert_allclose(summary["vs_random_mean"], 0.1)  # 0.5 - 0.4
    assert (summary["f1_real_mean"] == 0.5).all()
    assert raw_path.exists()
    assert summary_path.exists()

    runner.run_experiment(
        dataset_id="toy",
        target="target",
        generator_type="gaussian_copula",
        n_rows=20,
        n_seeds=1,
        test_size=0.30,
        output_dir=tmp_path,
    )
    assert calls["load_count"] == 1


def test_generate_reseeds_on_cache_hit(monkeypatch, tmp_path) -> None:
    import _exp_utils

    class Consuming:  # training draws from the global RNG, as CTGAN does
        def __init__(self, **_):
            pass

        def fit(self, real):
            self.real = real
            np.random.random(1000)

        def generate(self, n, seed=None):
            return self.real.sample(n, replace=True).reset_index(drop=True)

    monkeypatch.setattr(_exp_utils, "SYNTH_CACHE_DIR", tmp_path)
    monkeypatch.setitem(_exp_utils.GENERATORS, "gaussian", Consuming)
    rng = np.random.default_rng(6)
    real = pd.DataFrame({"a": rng.choice(["x", "y"], 200), "b": rng.normal(size=200)})
    _exp_utils.generate(real, 50, 11, "gaussian")
    after_miss = np.random.random()
    _exp_utils.generate(real, 50, 11, "gaussian")
    after_hit = np.random.random()
    assert after_miss == after_hit
    assert not list(tmp_path.glob(".*"))  # no leftover temp files


def test_atomic_write_leaves_no_temp_on_failure(tmp_path) -> None:
    import pytest

    import _exp_utils

    def boom(_):
        raise OSError("disk full")

    with pytest.raises(OSError):
        _exp_utils._atomic_write(tmp_path / "x.parquet", boom)
    assert list(tmp_path.iterdir()) == []


def test_tabddpm_budget_is_gradient_steps_not_epochs() -> None:
    import _exp_utils
    from tabular_polygraph.generators.tabddpm import DEFAULT_HYPERPARAMETERS

    assert _exp_utils.GENERATOR_SETTINGS["tabddpm"] == DEFAULT_HYPERPARAMETERS
    assert _exp_utils.generator_epochs("tabddpm", 2000) is None
    assert _exp_utils.generator_epochs("gaussian", 2000) is None
    assert (
        _exp_utils.generator_epochs("ctgan", 2000)
        == _exp_utils.DEFAULT_GENERATOR_EPOCHS
    )


def test_census_state_is_a_feature_for_every_seed() -> None:
    """Regression: a 50-level cap kept or dropped the 51-level 'state' column
    depending on the sample, and the test-set encoding used a different rule
    from the training encoding, so TSTR on Census raised KeyError."""
    import pytest

    import _exp_utils

    for seed in range(42, 47):
        try:
            train, test, _ = _exp_utils.utility_cohort(
                "census_acs", "household_income", 2000, seed
            )
        except (FileNotFoundError, ValueError) as exc:
            pytest.skip(str(exc))
        encoding = _exp_utils.UtilityEncoding(train, train, "household_income")
        assert any(f.startswith("ohe__state_") for f in encoding.feature_names), seed
        result = _exp_utils.utility_metrics_on_holdout(
            train, train, test, "household_income", seed
        )
        assert 0.0 < result["f1"] <= 1.0, seed


def test_id_like_columns_are_still_excluded() -> None:
    import _exp_utils

    df = pd.DataFrame(
        {"uid": [f"u{i}" for i in range(100)], "g": ["a", "b"] * 50, "y": [0, 1] * 50}
    )
    names = _exp_utils.UtilityEncoding(df, df, "y").feature_names
    assert not any(f.startswith("ohe__uid_") for f in names)
    assert any(f.startswith("ohe__g_") for f in names)


def test_every_frame_is_encoded_into_the_training_feature_space() -> None:
    """Levels come from the real training rows only: a level the training
    rows never show encodes as all zeros, and a training level missing from
    another frame is still a (zero) column."""
    import _exp_utils

    train = pd.DataFrame(
        {"g": ["a", "b", "c"] * 10, "x": np.arange(30.0), "y": [0, 1] * 15}
    )
    syn = pd.DataFrame({"g": ["a"] * 6, "x": np.arange(6.0), "y": [0, 1] * 3})
    test = pd.DataFrame({"g": ["d", "b"], "x": [1.0, 2.0], "y": [0, 1]})
    encoding = _exp_utils.UtilityEncoding(train, syn, "y")
    expected = ["x", "ohe__g_a", "ohe__g_b", "ohe__g_c"]
    for frame in (train, syn, test):
        assert encoding.features(frame).columns.tolist() == expected
    encoded_test = encoding.features(test)
    assert encoded_test.loc[0, ["ohe__g_a", "ohe__g_b", "ohe__g_c"]].sum() == 0.0
    assert encoded_test.loc[1, "ohe__g_b"] == 1.0
    assert encoding.features(syn)["ohe__g_b"].sum() == 0.0


def test_labels_use_training_median_and_categories() -> None:
    import _exp_utils

    train = pd.DataFrame({"x": np.arange(5.0), "y": [1.0, 2.0, 3.0, 4.0, 5.0]})
    other = pd.DataFrame({"x": [0.0, 0.0], "y": [3.0, 3.5]})
    assert _exp_utils.UtilityEncoding(train, train, "y").labels(other).tolist() == [
        0,
        1,
    ]

    train = pd.DataFrame({"x": np.arange(4.0), "y": ["lo", "hi", "lo", "hi"]})
    other = pd.DataFrame({"x": [0.0, 0.0], "y": ["hi", "unseen"]})
    assert _exp_utils.UtilityEncoding(train, train, "y").labels(other).tolist() == [
        0,
        -1,
    ]


def test_cache_key_follows_the_recipe(monkeypatch, tmp_path) -> None:
    import _exp_utils

    real = pd.DataFrame({"a": ["x", "y"] * 50, "b": np.arange(100.0)})
    base = _exp_utils.cohort_cache_path(real, 50, 1, "ctgan")
    assert base == _exp_utils.cohort_cache_path(real, 50, 1, "ctgan")  # stable
    monkeypatch.setattr(_exp_utils, "CACHE_VERSION", 999)
    assert _exp_utils.cohort_cache_path(real, 50, 1, "ctgan") != base
    monkeypatch.undo()
    monkeypatch.setattr(_exp_utils, "_code_fingerprint", lambda g: "changed")
    assert _exp_utils.cohort_cache_path(real, 50, 1, "ctgan") != base
    monkeypatch.undo()
    monkeypatch.setattr(_exp_utils, "_library_versions", lambda g: {"sdv": "0.0.0"})
    assert _exp_utils.cohort_cache_path(real, 50, 1, "ctgan") != base


def test_tabddpm_recipe_covers_its_libraries_and_model_code(monkeypatch) -> None:
    from importlib.metadata import version
    from pathlib import Path

    import _exp_utils

    recipe = _exp_utils.cohort_recipe("tabddpm", None)
    assert recipe["libraries"] == {
        lib: version(lib).split("+")[0] for lib in ("torch", "numpy", "scikit-learn")
    }
    assert recipe["settings"] == dict(
        sorted(_exp_utils.GENERATOR_SETTINGS["tabddpm"].items())
    )
    # Editing the ported model changes the key.
    read_bytes = Path.read_bytes
    monkeypatch.setattr(
        Path,
        "read_bytes",
        lambda self: read_bytes(self) + (b"#" if self.name == "model.py" else b""),
    )
    assert _exp_utils.cohort_recipe("tabddpm", None)["code"] != recipe["code"]


def test_cached_cohort_is_validated_and_documented(monkeypatch, tmp_path) -> None:
    import json

    import pytest

    import _exp_utils

    monkeypatch.setattr(_exp_utils, "SYNTH_CACHE_DIR", tmp_path)
    rng = np.random.default_rng(0)
    real = pd.DataFrame({"a": rng.choice(["x", "y"], 200), "b": rng.normal(size=200)})
    _exp_utils.generate(real, 60, 3, "gaussian")
    path = _exp_utils.cohort_cache_path(real, 60, 3, "gaussian")
    meta = json.loads(path.with_suffix(".json").read_text())
    assert meta["seed"] == 3 and meta["n"] == 60 and meta["device"] == "local"
    assert meta["generator"] == "GaussianCopulaGenerator" and "code" in meta

    pd.read_parquet(path).iloc[:10].to_parquet(path)  # corrupt the cached file
    with pytest.raises(RuntimeError, match="Cached cohort"):
        _exp_utils.generate(real, 60, 3, "gaussian")


def _label_case(labels=(0, 1)):
    rng = np.random.default_rng(0)
    x = rng.normal(size=400)
    lo, hi = labels
    y = pd.Series(np.where(x > 0, hi, lo))
    return pd.DataFrame({"x": x}), y


def test_label_curation_rejects_unseen_labels() -> None:
    import _exp_utils

    X, y = _label_case()
    y_syn = y.copy()
    y_syn.iloc[:20] = -1  # category the real data never shows
    keep, _ = _exp_utils.label_model_curation(X, y, X, y_syn, seed=0)
    assert not keep[:20].any()  # was: clipped to class 0 and often kept
    assert keep[20:].mean() > 0.8


def test_label_curation_handles_non_contiguous_classes() -> None:
    """Classes {0, 2}: using the label as a column index reads the wrong
    (or a non-existent) probability column."""
    import _exp_utils

    X, y = _label_case(labels=(0, 2))
    keep, _ = _exp_utils.label_model_curation(X, y, X, y, seed=0)
    assert keep.mean() > 0.9  # correct labels are kept
    flipped = y.map({0: 2, 2: 0})
    keep_flipped, _ = _exp_utils.label_model_curation(X, y, X, flipped, seed=0)
    assert keep_flipped.mean() < 0.2  # wrong labels are rejected


def test_benchmark_cohort_splits_only_utility_datasets(monkeypatch) -> None:
    import _exp_utils

    real = pd.DataFrame({"x": np.arange(100.0), "y": [0, 1] * 50})
    monkeypatch.setattr(_exp_utils, "full_cohort", lambda ds, n, seed: real)
    monkeypatch.setattr(
        _exp_utils, "UTILITY_TARGETS", {"with_target": ("y", "classification")}
    )
    train, test, n = _exp_utils.benchmark_cohort("with_target", 100, 42)
    assert (len(train), len(test), n) == (70, 30, 100)
    train, test, n = _exp_utils.benchmark_cohort("no_target", 100, 42)
    assert test is None and len(train) == n == 100


def test_random_filter_keeps_the_requested_rows_and_averages_draws(monkeypatch) -> None:
    import _exp_utils

    sizes, rows_seen = [], []

    def utility(train, syn, test, target, seed):
        sizes.append(len(syn))
        rows_seen.append(tuple(syn.index))
        return {"f1": len(sizes) / 10}

    monkeypatch.setattr(_exp_utils, "utility_metrics_on_holdout", utility)
    syn = pd.DataFrame({"x": np.arange(50.0)})
    f1 = _exp_utils.random_filter_utility(syn, syn, syn, "x", keep=20, seed=1)
    assert sizes == [20] * _exp_utils.RANDOM_FILTER_DRAWS
    assert len(set(rows_seen)) == _exp_utils.RANDOM_FILTER_DRAWS  # distinct draws
    assert f1 == pytest.approx(np.mean([0.1, 0.2, 0.3, 0.4, 0.5]))
    assert np.isnan(
        _exp_utils.random_filter_utility(syn, syn, syn, "x", keep=5, seed=1)
    )


def test_cpu_and_cuda_builds_share_a_cache_key(monkeypatch) -> None:
    import importlib.metadata

    import _exp_utils

    real = pd.DataFrame({"a": ["x", "y"] * 50, "b": np.arange(100.0)})
    monkeypatch.setattr(importlib.metadata, "version", lambda lib: "2.14.1+cu130")
    cuda13 = _exp_utils.cohort_cache_path(real, 50, 1, "tabddpm")
    monkeypatch.setattr(importlib.metadata, "version", lambda lib: "2.14.1+cu126")
    assert _exp_utils.cohort_cache_path(real, 50, 1, "tabddpm") == cuda13
    monkeypatch.setattr(importlib.metadata, "version", lambda lib: "2.15.0+cu126")
    assert _exp_utils.cohort_cache_path(real, 50, 1, "tabddpm") != cuda13


def test_seed_summary_is_the_mean_with_a_95_percent_t_interval() -> None:
    from scipy import stats

    frame = pd.DataFrame(
        {
            "g": ["a"] * 5 + ["b"],
            "x": [1.0, 2.0, 3.0, 4.0, np.nan, 7.0],  # a NaN seed is left out
            "y": 1.0,
        }
    )
    out = seed_summary(frame, ["g"], ["x", "y"]).set_index("g")
    assert list(out.columns) == [
        f"{m}_{s}" for m in ("x", "y") for s in ("mean", "sem", "ci_low", "ci_high")
    ]
    low, high = stats.t.interval(0.95, 3, loc=2.5, scale=stats.sem([1, 2, 3, 4]))
    assert out.loc["a", "x_mean"] == 2.5
    assert out.loc["a", ["x_ci_low", "x_ci_high"]].tolist() == pytest.approx(
        [low, high], abs=1e-4
    )
    assert out.loc["a", "y_ci_low"] == out.loc["a", "y_ci_high"] == 1.0  # constant
    assert out.loc["b", "x_mean"] == 7.0  # one seed: no spread
    assert out.loc["b", ["x_sem", "x_ci_low", "x_ci_high"]].isna().all()
