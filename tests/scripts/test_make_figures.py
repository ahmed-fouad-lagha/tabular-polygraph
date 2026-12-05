"""make_figures: the figure is written from the outputs, or skipped without them."""

import importlib.util
import sys
from pathlib import Path

import pandas as pd
import pytest

pytest.importorskip("matplotlib")

SCRIPTS = Path(__file__).resolve().parents[2] / "scripts"
sys.path.insert(0, str(SCRIPTS))
_spec = importlib.util.spec_from_file_location(
    "make_figures", SCRIPTS / "make_figures.py"
)
mf = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(mf)


def test_fidelity_vs_integrity_is_written(tmp_path):
    out = tmp_path / "outputs"
    out.mkdir()
    pd.DataFrame(
        [
            {
                "dataset": d,
                "generator": g,
                "seed": s,
                "ks_complement": 0.9,
                "hif_score": 0.5,
            }
            for d in ("adult", "credit")
            for g in ("ctgan", "vine")
            for s in (1, 2)
        ]
    ).to_csv(out / "full_benchmark.csv", index=False)
    pd.DataFrame(
        [{"dataset": "adult", "split": "held_out", "hif_score_mean": 0.95}]
    ).to_csv(out / "real_data_reference.csv", index=False)
    path = mf.fidelity_vs_integrity(out, tmp_path / "figures")
    assert path.exists() and path.with_suffix(".png").exists()


def test_missing_benchmark_is_skipped(tmp_path):
    assert mf.fidelity_vs_integrity(tmp_path, tmp_path / "figures") is None
