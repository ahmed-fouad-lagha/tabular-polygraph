"""Script 28: paired per-seed detection differences, HIF minus a baseline."""

import importlib.util
from pathlib import Path

import numpy as np
import pandas as pd

SCRIPTS = Path(__file__).resolve().parents[2] / "scripts"
_spec = importlib.util.spec_from_file_location(
    "detection_paired_differences", SCRIPTS / "28_detection_paired_differences.py"
)
mod = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(mod)


def test_paired_mean_and_interval():
    out = mod.paired(np.array([0.1, 0.2, 0.3]))
    assert out["n_seeds"] == 3 and np.isclose(out["mean"], 0.2)
    assert out["ci_low"] < 0.2 < out["ci_high"]
    assert np.isnan(mod.paired(np.array([0.1]))["ci_low"])


def test_differences_are_hif_minus_baseline_per_seed():
    rows = []
    for seed in (1, 2, 3):
        for method, auc in (("HIF", 0.9 + seed / 100), ("FRaC", 0.8)):
            rows.append(
                {
                    "seed": seed,
                    "cohort": "real",
                    "kind": "error",
                    "corruption": "conditional_swap",
                    "level": 0.4,
                    "method": method,
                    "roc_auc": auc,
                    "recall": 0.5,
                }
            )
    out = pd.DataFrame(mod.differences(pd.DataFrame(rows), "census_acs"))
    auc = out[(out["baseline"] == "FRaC") & (out["metric"] == "roc_auc")].iloc[0]
    assert np.isclose(auc["mean"], 0.12)
    assert set(out["baseline"]) == {"FRaC"}  # baselines without rows skipped
