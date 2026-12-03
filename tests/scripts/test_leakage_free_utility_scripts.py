"""Scripts 03, 06, 10 and 19: fitted components see only the real training split.

Each script is run with its data, generator, auditor and utility functions
replaced by recorders that log which real rows (by ``row_id``) reach them.
The generator, the auditor, the rule miner and the downstream model must see
exactly the training split; the downstream evaluation must see exactly the
test split, and the two must be disjoint.
"""

import importlib.util
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

SCRIPTS = Path(__file__).resolve().parents[2] / "scripts"
sys.path.insert(0, str(SCRIPTS))

from _detection import ERROR_TYPES  # noqa: E402


def _load(name: str, filename: str):
    spec = importlib.util.spec_from_file_location(name, SCRIPTS / filename)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


cross_arch = _load("cross_arch_lf", "03_cross_architecture_benchmark.py")
ablation = _load("ablation_lf", "06_component_ablation_study.py")
threshold = _load("threshold_lf", "10_threshold_utility_sensitivity.py")

N_REAL, N_TRAIN = 40, 28
TRAIN_IDS, TEST_IDS = set(range(N_TRAIN)), set(range(N_TRAIN, N_REAL))


class Recorder:
    """Fakes for the shared experiment utilities that log the rows they see."""

    def __init__(self):
        self.seen: dict[str, set] = {}
        self.test_rows: set = set()

    def _log(self, key: str, frame: pd.DataFrame) -> None:
        self.seen.setdefault(key, set()).update(frame["row_id"])

    def utility_cohort(self, dataset, target, n, seed, test_size=0.30):
        real = pd.DataFrame(
            {"row_id": range(N_REAL), "x": np.arange(N_REAL, dtype=float)}
        )
        return real.iloc[:N_TRAIN], real.iloc[N_TRAIN:], N_REAL

    def benchmark_cohort(self, dataset, n, seed):
        return self.utility_cohort(dataset, "y", n, seed)

    def generate(self, train, n, seed, generator):
        self._log("generator", train)
        # Synthetic rows carry no real row ids.
        return pd.DataFrame({"row_id": np.full(n, -1), "x": np.zeros(n)})

    def audit_hif(self, train, syn, seed=0, **kwargs):
        self._log("auditor", train)
        return {
            "row_flags": np.zeros(len(syn), dtype=bool),
            "hif_score": 1.0,
            "violation_rate": 0.0,
            "lse_violation_rate": 0.0,
        }

    def aggregate_metrics(self, train, syn, seed):
        self._log("metrics", train)
        return {
            "ks_complement": 1.0,
            "association_similarity": 1.0,
            "moment_matching": 1.0,
            "tv_complement": 1.0,
        }

    def rule_mask(self, train, syn):
        self._log("rules", train)
        return np.zeros(len(syn))

    def utility_metrics_on_holdout(self, train, syn, test, target, seed):
        self._log("utility", train)
        self.test_rows.update(test["row_id"])
        return {"f1": 0.5, "accuracy": 0.5}

    def install(self, monkeypatch, module, names):
        for name in names:
            monkeypatch.setattr(module, name, getattr(self, name))

    def assert_leakage_free(self, components):
        assert set(self.seen) == set(components)
        for component in components:
            assert self.seen[component] == TRAIN_IDS, component
        assert self.test_rows == TEST_IDS


def test_cross_architecture_cell_is_leakage_free(monkeypatch):
    rec = Recorder()
    rec.install(
        monkeypatch,
        cross_arch,
        [
            "benchmark_cohort",
            "generate",
            "audit_hif",
            "aggregate_metrics",
            "utility_metrics_on_holdout",
        ],
    )
    row = cross_arch._run_cell(
        "census_acs", "household_income", "classification", "ctgan", 42, N_REAL
    )
    rec.assert_leakage_free(["generator", "auditor", "metrics", "utility"])
    assert (row["n_real_train"], row["n_real_test"]) == (N_TRAIN, N_REAL - N_TRAIN)


class FakeAuditor:
    """HIF stand-in that logs its fitting rows and flags every other row."""

    def __init__(self, rec, fail=False):
        self.rec, self.fail = rec, fail

    def fit(self, train, calibration_data=None):
        if self.fail:
            raise ValueError("auditor failed")
        self.rec._log("auditor", train)
        return self

    def score(self, rows):
        n = len(rows)
        validity = np.ones(n)
        validity[::2] = 0.0
        return {
            "row_validity": validity,
            "target_frr": 0.05,
            "calibration_validity": np.linspace(0.01, 1.0, 50),
            "row_attribution": np.full(n, None, dtype=object),
            "row_attribution_layer": np.full(n, None, dtype=object),
        }


def test_ablation_utility_is_leakage_free(monkeypatch):
    rec = Recorder()
    rec.install(
        monkeypatch,
        ablation,
        ["utility_cohort", "generate", "utility_metrics_on_holdout"],
    )
    monkeypatch.setattr(
        ablation, "variant_auditor", lambda variant, seed: FakeAuditor(rec)
    )
    rows = ablation.utility_seed("census_acs", N_REAL, 42, "ctgan")
    rec.assert_leakage_free(["generator", "auditor", "utility"])
    assert [r["variant"] for r in rows] == list(ablation.VARIANTS)
    assert all(r["retention"] == 0.5 for r in rows)


def test_random_filter_matches_the_variants_retention(monkeypatch):
    rec = Recorder()
    rec.install(
        monkeypatch,
        ablation,
        ["utility_cohort", "generate", "utility_metrics_on_holdout"],
    )
    kept = []
    monkeypatch.setattr(
        ablation,
        "random_filter_utility",
        lambda train, syn, test, target, keep, seed: kept.append(keep) or 0.5,
    )
    monkeypatch.setattr(
        ablation, "variant_auditor", lambda variant, seed: FakeAuditor(rec)
    )
    rows = ablation.utility_seed("census_acs", N_REAL, 42, "ctgan")
    # the fake auditor flags every other row: each variant keeps half
    assert kept == [N_REAL // 2] * len(ablation.VARIANTS)
    assert all(r["f1_random"] == 0.5 for r in rows)


def test_ablation_does_not_swallow_auditor_errors(monkeypatch):
    rec = Recorder()
    rec.install(
        monkeypatch,
        ablation,
        ["utility_cohort", "generate", "utility_metrics_on_holdout"],
    )
    monkeypatch.setattr(
        ablation, "variant_auditor", lambda variant, seed: FakeAuditor(rec, fail=True)
    )
    with pytest.raises(ValueError, match="auditor failed"):
        ablation.utility_seed("census_acs", N_REAL, 42, "ctgan")


def test_variants_cover_every_layer_subset_and_aggregator():
    from tabular_polygraph._config import HIF_ABLATION_MODES, HIF_AGGREGATIONS

    modes = {m for m, _ in ablation.VARIANTS.values()}
    aggregations = {a for m, a in ablation.VARIANTS.values() if m == "full"}
    assert modes == set(HIF_ABLATION_MODES)
    assert aggregations == set(HIF_AGGREGATIONS)


def test_ablation_detection_reports_every_variant_and_error(monkeypatch):
    rng = np.random.default_rng(0)
    x = rng.normal(size=200)
    real = pd.DataFrame({"x": x, "y": 2 * x, "g": np.where(x > 0, "a", "b")})
    monkeypatch.setattr(ablation, "full_cohort", lambda ds, n, seed: real)
    monkeypatch.setattr(
        ablation, "variant_auditor", lambda variant, seed: FakeAuditor(Recorder())
    )
    monkeypatch.setattr(Recorder, "_log", lambda self, key, frame: None)
    rows = pd.DataFrame(ablation.detection_seed("toy", 200, 42, [0.2]))
    assert len(rows) == len(ablation.VARIANTS) * len(ERROR_TYPES)
    assert rows["genuine_frr"].eq(0.5).all()
    assert rows["roc_auc"].notna().all()


def test_threshold_sensitivity_is_leakage_free(monkeypatch, tmp_path):
    rec = Recorder()
    rec.install(
        monkeypatch,
        threshold,
        [
            "utility_cohort",
            "generate",
            "audit_hif",
            "rule_mask",
            "utility_metrics_on_holdout",
        ],
    )
    monkeypatch.setattr(
        threshold, "flags_at_frr", lambda res, frr: np.zeros(N_REAL, dtype=bool)
    )
    threshold.run_threshold_sensitivity(
        "census_acs", "household_income", N_REAL, 1, "ctgan", tmp_path
    )
    rec.assert_leakage_free(["generator", "auditor", "rules", "utility"])


def test_threshold_summary_pairs_by_seed_when_a_seed_is_missing():
    """A NaN filtered F1 must drop that seed from both arms, not misalign them."""
    frr = threshold.TARGET_FRRS[0]
    raw = pd.DataFrame(
        {
            "seed": [1, 2, 3, 4],
            "target_frr": frr,
            "full_f1": [0.50, 0.60, 0.70, 0.80],
            "filtered_f1": [np.nan, 0.61, 0.71, 0.81],
            "retention": 95.0,
        }
    )
    row = threshold.summarize(raw).set_index("target_frr").loc[frr]
    assert row["delta_f1"] == pytest.approx(0.01)


def test_leakage_free_runner_never_passes_test_rows_to_fitters(
    tmp_path, monkeypatch
) -> None:
    import _exp_utils

    runner = _load("leakage_free_utility", "19_leakage_free_utility.py")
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
