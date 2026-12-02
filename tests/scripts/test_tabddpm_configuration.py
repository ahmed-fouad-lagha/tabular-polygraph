"""Script 24: TabDDPM candidates scored by convergence diagnostics."""

import importlib.util
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

pytest.importorskip("torch")

SCRIPTS = Path(__file__).resolve().parents[2] / "scripts"
sys.path.insert(0, str(SCRIPTS))
_spec = importlib.util.spec_from_file_location(
    "tabddpm_configuration", SCRIPTS / "24_tabddpm_configuration.py"
)
mod = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(mod)


@pytest.fixture
def tiny(monkeypatch):
    rng = np.random.default_rng(0)
    x = rng.normal(size=200)
    real = pd.DataFrame({"x": x, "y": 2 * x, "g": rng.choice(["a", "b"], 200)})
    monkeypatch.setattr(mod, "benchmark_cohort", lambda ds, n, seed: (real, None, 200))
    monkeypatch.setitem(
        mod.GENERATOR_SETTINGS,
        "tabddpm",
        {"steps": 20, "num_timesteps": 10, "hidden_layers": 1, "hidden_units": 16},
    )
    monkeypatch.setattr(
        mod, "TABDDPM_CANDIDATES", {"base": {}, "wd0": {"weight_decay": 0.0}}
    )


def test_candidate_reports_diagnostics_and_overrides(tiny):
    row = mod.run_candidate("toy", "wd0", 42, 200)
    assert row["weight_decay"] == 0.0
    assert {"share_at_min_or_max", "real_share", "mean_ks", "device"} <= set(row)


def test_finished_candidates_are_skipped(tiny, monkeypatch, tmp_path):
    calls = []
    original = mod.run_candidate
    monkeypatch.setattr(
        mod,
        "run_candidate",
        lambda *a: calls.append(a[:2]) or original(*a),
    )
    argv = ["x", "--datasets", "toy", "--output-dir", str(tmp_path)]
    monkeypatch.setattr(sys, "argv", argv)
    mod.main()
    mod.main()  # second run: everything checkpointed
    assert calls == [("toy", "base"), ("toy", "wd0")]
    assert len(pd.read_csv(tmp_path / "tabddpm_configuration.csv")) == 2
