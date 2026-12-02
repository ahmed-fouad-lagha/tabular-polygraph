"""Shared detection protocol (scripts/_detection.py)."""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts"))

import _detection as det  # noqa: E402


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
    model, cal, evaluation = det.split_real(real, seed=1)
    ids = [set(p["row_id"]) for p in (model, cal, evaluation)]
    assert [len(s) for s in ids] == [300, 100, 100]
    assert not (ids[0] & ids[1] or ids[0] & ids[2] or ids[1] & ids[2])


def test_detection_metrics_by_hand():
    marked = np.array([1, 1, 0, 0], dtype=bool)
    flags = np.array([1, 0, 1, 0], dtype=bool)
    scores = np.array([0.9, 0.8, 0.7, 0.1])
    m = det.detection_metrics(marked, flags, scores, "error")
    assert (m["precision"], m["recall"]) == (0.5, 0.5)
    assert (m["flag_rate_marked"], m["flag_rate_unmarked"]) == (0.5, 0.5)
    assert m["roc_auc"] == 1.0
    assert np.isnan(det.detection_metrics(marked, flags, scores, "control")["f1"])


def test_attribution_counts_only_flagged_corrupted_rows():
    changed = pd.DataFrame(
        {"a": [True, True, False, True], "b": [False, True, False, False]}
    )
    flags = np.array([True, True, True, False])
    blamed = np.array(["a", "a", "b", "a"], dtype=object)
    m = det.attribution_metrics(changed, flags, blamed)
    # rows 0 and 1 are flagged and corrupted; both blame a changed column
    assert m == {
        "attribution_accuracy": 1.0,
        "attribution_random": pytest.approx((0.5 + 1.0) / 2),
        "n_attributed": 2,
    }
    assert np.isnan(
        det.attribution_metrics(changed, flags, None)["attribution_accuracy"]
    )


def test_corruption_cell_independent_of_other_cells():
    """A cell must not depend on which cells ran before it."""
    rows, reference = _table(120, 1), _table(300, 2)

    def cell(strategy, level, seed=42, cohort="real"):
        return det.corrupt(strategy, rows, reference, reference, level, seed, cohort)

    alone, changed_alone = cell("marginal_resampling", 0.4)
    for strategy in det.CORRUPTIONS:  # other cells first
        for level in (0.1, 0.2):
            cell(strategy, level)
    again, changed_again = cell("marginal_resampling", 0.4)
    pd.testing.assert_frame_equal(alone, again)
    pd.testing.assert_frame_equal(changed_alone, changed_again)
    _, other_seed = cell("marginal_resampling", 0.4, seed=43)
    _, other_cohort = cell("marginal_resampling", 0.4, cohort="synthetic")
    assert not changed_alone.equals(other_seed)
    assert not changed_alone.equals(other_cohort)


def test_hif_outputs_refuse_another_target_rate():
    n = 4
    result = {
        "target_frr": 0.05,
        "row_validity": np.ones(n),
        "calibration_validity": np.linspace(0.01, 1, 50),
        "row_attribution": np.full(n, None, dtype=object),
        "row_attribution_layer": np.full(n, None, dtype=object),
    }
    assert det.hif_outputs(result)["flags"].shape == (n,)
    with pytest.raises(ValueError, match="flags and blamed columns would disagree"):
        det.hif_outputs(result, target_frr=0.10)
