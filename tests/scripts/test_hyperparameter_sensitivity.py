"""Script 07: HIF is evaluated on held-out rows, not on its own fit rows."""

import importlib.util
import sys
from pathlib import Path

import numpy as np
import pandas as pd

SCRIPTS = Path(__file__).resolve().parents[2] / "scripts"
sys.path.insert(0, str(SCRIPTS))
_spec = importlib.util.spec_from_file_location(
    "sensitivity", SCRIPTS / "07_hyperparameter_sensitivity.py"
)
mod = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(mod)


def test_split_is_disjoint_and_marks_exactly_the_changed_rows():
    rng = np.random.default_rng(0)
    real = pd.DataFrame(
        {"id": np.arange(400), "g": rng.choice(["a", "b", "c"], 400)}
    ).astype({"id": float})
    for seed in range(40, 45):  # several seeds: a re-drawn row often keeps its value
        fit, evaluated, corrupted = mod.split_and_corrupt(real, seed=seed)
        assert set(fit["id"]).isdisjoint(evaluated["id"])  # held-out evaluation
        assert corrupted.sum() <= round(0.05 * len(evaluated))
        genuine = evaluated.merge(real, on=["id", "g"], how="left", indicator=True)
        is_genuine = (genuine["_merge"] == "both").to_numpy()
        assert (is_genuine == ~corrupted).all()  # marked exactly when changed
