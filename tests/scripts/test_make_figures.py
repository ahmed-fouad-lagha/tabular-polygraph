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


def _written(path):
    return path is not None and path.exists() and path.with_suffix(".png").exists()


def test_detection_is_written(tmp_path):
    rows = [
        {
            "seed": s,
            "cohort": "real",
            "kind": "error",
            "corruption": c,
            "level": 0.4,
            "method": m,
            "roc_auc": 0.5 + 0.1 * s,
        }
        for s in (1, 2)
        for c in mf.CORRUPTIONS
        for m in ("HIF", "FRaC", "Long et al. rules")
    ]
    pd.DataFrame(rows).to_csv(tmp_path / "detection_census_acs_raw.csv", index=False)
    assert _written(mf.detection(tmp_path, tmp_path / "figures"))


def test_layer_rejections_is_written(tmp_path):
    pd.DataFrame(
        [
            {"seed": s, "dataset": d, "generator": g, **dict.fromkeys(mf.LAYERS, 0.2)}
            for s in (1, 2)
            for d in ("adult", "credit")
            for g in ("ctgan", "vine")
        ]
    ).to_csv(tmp_path / "full_benchmark.csv", index=False)
    assert _written(mf.layer_rejections(tmp_path, tmp_path / "figures"))


def test_dimensionality_is_written(tmp_path):
    pd.DataFrame(
        [
            {
                "seed": s,
                "width": w,
                "variant": f"Full ({a})",
                "corruption": "conditional_swap",
                "level": 0.4,
                "genuine_frr": 0.05,
                "roc_auc": 0.8,
            }
            for s in (1, 2)
            for w in (4, 8)
            for a in mf.AGGREGATORS
        ]
    ).to_csv(tmp_path / "aggregator_dimensionality_credit_raw.csv", index=False)
    assert _written(mf.dimensionality(tmp_path, tmp_path / "figures"))


def test_filtering_effects_is_written(tmp_path):
    pd.DataFrame(
        [
            {
                "dataset": d,
                "generator": g,
                "n": 10,
                "delta": 0.1,
                "ci_low": 0.0,
                "ci_high": 0.2,
                "sig_bonf": g == "ctgan",
            }
            for d in ("adult", "credit")
            for g in ("ctgan", "vine")
        ]
    ).to_csv(tmp_path / "multiple_comparisons.csv", index=False)
    assert _written(mf.filtering_effects(tmp_path, tmp_path / "figures"))


def test_every_figure_skips_missing_inputs(tmp_path):
    for make in mf.FIGURES.values():
        assert make(tmp_path, tmp_path / "figures") is None
