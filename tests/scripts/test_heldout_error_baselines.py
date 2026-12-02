"""Script 05: detection benchmark at a shared false-rejection rate."""

import importlib.util
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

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


def test_split_is_disjoint_and_sized():
    real = _table(500).assign(row_id=range(500))
    model, cal, evaluation = mod.split_real(real, seed=1)
    ids = [set(p["row_id"]) for p in (model, cal, evaluation)]
    assert [len(s) for s in ids] == [300, 100, 100]
    assert not (ids[0] & ids[1] or ids[0] & ids[2] or ids[1] & ids[2])


def test_detection_metrics_by_hand():
    marked = np.array([1, 1, 0, 0], dtype=bool)
    flags = np.array([1, 0, 1, 0], dtype=bool)
    scores = np.array([0.9, 0.8, 0.7, 0.1])
    m = mod.detection_metrics(marked, flags, scores, "error")
    assert (m["precision"], m["recall"]) == (0.5, 0.5)
    assert (m["flag_rate_marked"], m["flag_rate_unmarked"]) == (0.5, 0.5)
    assert m["roc_auc"] == 1.0
    assert np.isnan(mod.detection_metrics(marked, flags, scores, "control")["f1"])


def test_attribution_counts_only_flagged_corrupted_rows():
    changed = pd.DataFrame(
        {"a": [True, True, False, True], "b": [False, True, False, False]}
    )
    flags = np.array([True, True, True, False])
    blamed = np.array(["a", "a", "b", "a"], dtype=object)
    m = mod.attribution_metrics(changed, flags, blamed)
    # rows 0 and 1 are flagged and corrupted; both blame a changed column
    assert m == {
        "attribution_accuracy": 1.0,
        "attribution_random": pytest.approx((0.5 + 1.0) / 2),
        "n_attributed": 2,
    }
    assert np.isnan(
        mod.attribution_metrics(changed, flags, None)["attribution_accuracy"]
    )


def test_corruption_cell_independent_of_other_cells():
    """A cell must not depend on which cells ran before it."""
    rows, reference = _table(120, 1), _table(300, 2)

    def cell(strategy, level, seed=42, cohort="real"):
        return mod.corrupt(strategy, rows, reference, reference, level, seed, cohort)

    alone, changed_alone = cell("marginal_resampling", 0.4)
    for strategy in mod.CORRUPTIONS:  # other cells first
        for level in (0.1, 0.2):
            cell(strategy, level)
    again, changed_again = cell("marginal_resampling", 0.4)
    pd.testing.assert_frame_equal(alone, again)
    pd.testing.assert_frame_equal(changed_alone, changed_again)
    _, other_seed = cell("marginal_resampling", 0.4, seed=43)
    _, other_cohort = cell("marginal_resampling", 0.4, cohort="synthetic")
    assert not changed_alone.equals(other_seed)
    assert not changed_alone.equals(other_cohort)


def test_seed_run_shares_the_calibration_rows_and_reports_everything(monkeypatch):
    real = _table(400, 3)
    monkeypatch.setattr(mod, "full_cohort", lambda ds, n, seed: real)
    monkeypatch.setattr(
        mod,
        "generate",
        lambda train, n, seed, gen: train.sample(n, replace=True, random_state=0),
    )
    calibrated = []
    original_fit = mod.CalibratedDetector.fit

    def spy(self, model, cal):
        calibrated.append(len(cal))
        return original_fit(self, model, cal)

    monkeypatch.setattr(mod.CalibratedDetector, "fit", spy)
    cheap = {"LOF": mod.LOFDetector(), "Rules": mod.LongRulesDetector()}
    monkeypatch.setattr(mod, "baselines", lambda dataset, seed: cheap)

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
