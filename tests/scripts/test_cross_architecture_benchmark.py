"""Script 03: results and failures are kept apart; resume is reliable."""

import importlib.util
import sys
from pathlib import Path

import pandas as pd
import pytest

SCRIPTS = Path(__file__).resolve().parents[2] / "scripts"
sys.path.insert(0, str(SCRIPTS))
_spec = importlib.util.spec_from_file_location(
    "cross_arch", SCRIPTS / "03_cross_architecture_benchmark.py"
)
mod = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(mod)


def _fake_cell(ds, target, task, gen, seed, n_rows):
    if gen == "broken":
        raise RuntimeError("boom")
    return {
        "dataset": ds,
        "target": target,
        "task": task,
        "generator": gen,
        "seed": seed,
        "rows": n_rows,
        "retention_pct": 90.0,
        "ks_complement": 0.9,
        "association_similarity": 0.9,
        "moment_matching": 0.9,
        "tv_complement": 0.9,
        "alpha_precision": 0.9,
        "beta_recall": 0.5,
        "hif_score": 0.95,
        "violation_rate": 0.05,
        "lse_violation_rate": 0.0,
        "nic_violation_rate": 0.0,
        "rule_violation_rate": 0.0,
        "f1_full": 0.8,
        "f1_hif": 0.81,
    }


def test_failures_are_separate_retried_and_reported(monkeypatch, tmp_path):
    monkeypatch.setattr(mod, "_run_cell", _fake_cell)
    datasets = [("census_acs", "household_income", "classification")]
    with pytest.raises(SystemExit, match="1 cell"):
        mod.run_benchmark(datasets, ["gaussian", "broken"], 1, 100, tmp_path)
    results = pd.read_csv(tmp_path / "full_benchmark.csv")
    errors = pd.read_csv(tmp_path / "full_benchmark_errors.csv")
    assert results["generator"].tolist() == ["gaussian"]  # no error rows mixed in
    assert errors["generator"].tolist() == ["broken"]
    assert mod._done_cells(tmp_path / "full_benchmark.csv", 100) == {
        ("census_acs", "gaussian", 42)
    }

    # Resume: the done cell is skipped, the failed one retried.
    calls = []
    monkeypatch.setattr(
        mod,
        "_run_cell",
        lambda *c: calls.append(c[3]) or _fake_cell(*c[:3], "gaussian", *c[4:]),
    )
    mod.run_benchmark(datasets, ["gaussian", "broken"], 1, 100, tmp_path)
    assert calls == ["broken"]

    # Another --rows must not be appended to these cells.
    with pytest.raises(SystemExit, match="rows"):
        mod.run_benchmark(datasets, ["gaussian"], 1, 200, tmp_path)


def test_append_rejects_mismatched_columns(tmp_path):
    path = tmp_path / "x.csv"
    mod._append_row(path, {"a": 1, "b": 2})
    with pytest.raises(RuntimeError, match="columns"):
        mod._append_row(path, {"a": 1, "c": 3})
