"""Script 05: detection benchmark at a shared false-rejection rate."""

import importlib.util
import sys
from pathlib import Path

import numpy as np
import pandas as pd

SCRIPTS = Path(__file__).resolve().parents[2] / "scripts"
sys.path.insert(0, str(SCRIPTS))
_spec = importlib.util.spec_from_file_location(
    "heldout_errors", SCRIPTS / "05_heldout_error_baselines.py"
)
mod = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(mod)


def _table(n, seed=0):
    rng = np.random.default_rng(seed)
    x = rng.normal(size=n)
    return pd.DataFrame(
        {
            "x": x,
            "y": 2 * x + rng.normal(scale=0.1, size=n),
            "k": rng.integers(0, 5, n),
            "g": np.where(x > 0, "pos", "neg"),
        }
    )


def test_seed_run_shares_the_calibration_rows_and_reports_everything(monkeypatch):
    real = _table(400, 3)
    monkeypatch.setattr(mod, "full_cohort", lambda ds, n, seed: real)
    monkeypatch.setattr(
        mod,
        "generate",
        lambda train, n, seed, gen: train.sample(n, replace=True, random_state=0),
    )
    import _detection
    from _baselines import CalibratedDetector, LOFDetector, LongRulesDetector

    calibrated = []
    original_fit = CalibratedDetector.fit

    def spy(self, model, cal):
        calibrated.append(len(cal))
        return original_fit(self, model, cal)

    monkeypatch.setattr(CalibratedDetector, "fit", spy)
    cheap = {"LOF": LOFDetector(), "Rules": LongRulesDetector()}
    monkeypatch.setattr(_detection, "comparators", lambda dataset, seed: cheap)

    results, genuine = mod.run_seed("toy", 400, 42, [0.2])
    raw = pd.DataFrame(results)
    assert calibrated == [80, 80]  # every baseline: the same 20% calibration rows
    assert set(raw["method"]) == {"HIF", "LOF", "Rules"}
    assert set(raw.query("cohort == 'real'")["corruption"]) == set(mod.ERROR_TYPES)
    assert set(raw.query("cohort == 'synthetic'")["corruption"]) == set(mod.CORRUPTIONS)
    swap = raw.query("cohort == 'real' and corruption == 'conditional_swap'")
    assert swap["attribution_accuracy"].notna().any()  # HIF names a column
    assert {g["method"] for g in genuine} == {"HIF", "LOF", "Rules"}
    assert all(g["n"] == 80 for g in genuine)
