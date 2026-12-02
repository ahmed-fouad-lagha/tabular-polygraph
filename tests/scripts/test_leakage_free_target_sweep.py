"""Script 20: every fitted component sees only the training split."""

import importlib.util
import sys
from pathlib import Path

import numpy as np
import pandas as pd

SCRIPTS = Path(__file__).resolve().parents[2] / "scripts"
sys.path.insert(0, str(SCRIPTS))
_spec = importlib.util.spec_from_file_location(
    "target_sweep", SCRIPTS / "20_leakage_free_target_sweep.py"
)
mod = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(mod)


def test_sweep_is_leakage_free_and_covers_every_dataset(monkeypatch, tmp_path):
    seen: dict[str, set] = {"generator": set(), "auditor": set(), "utility": set()}
    tests: set = set()

    def fake_cohort(dataset, target, n, seed, test_size=0.30):
        real = pd.DataFrame({"row_id": range(40), "x": np.arange(40.0)})
        return real.iloc[:28], real.iloc[28:], 40

    def fake_generate(train, n, seed, generator):
        seen["generator"] |= set(train["row_id"])
        return train.sample(n, replace=True, random_state=0).reset_index(drop=True)

    class FakeAuditor:
        def __init__(self, cfg):
            self.oracle = type("O", (), {"hubs": ["x"]})()

        def fit(self, train):
            seen["auditor"] |= set(train["row_id"])
            return self

        def score(self, syn):
            return {"row_flags": np.zeros(len(syn), dtype=bool)}

    def fake_utility(train, syn, test, target, seed):
        seen["utility"] |= set(train["row_id"])
        tests.update(test["row_id"])
        return {"f1": 0.5}

    monkeypatch.setattr(mod, "utility_cohort", fake_cohort)
    monkeypatch.setattr(mod, "generate", fake_generate)
    monkeypatch.setattr(mod, "HIFAuditor", FakeAuditor)
    monkeypatch.setattr(mod, "utility_metrics_on_holdout", fake_utility)

    raw_path, _ = mod.run(n_seeds=1, output_dir=tmp_path)
    raw = pd.read_csv(raw_path)
    assert seen["generator"] == seen["auditor"] == seen["utility"] == set(range(28))
    assert tests.isdisjoint(seen["generator"])
    expected = sum(len(t) for _, t in mod.SWEEPS.values()) * len(mod.GENERATORS)
    assert len(raw) == expected
    assert set(raw["dataset"]) == set(mod.SWEEPS)
