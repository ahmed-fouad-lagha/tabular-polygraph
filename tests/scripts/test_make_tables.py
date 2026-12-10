"""make_tables: cell formatting, table layout, and numbers equal to the outputs."""

import importlib.util
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

SCRIPTS = Path(__file__).resolve().parents[2] / "scripts"
sys.path.insert(0, str(SCRIPTS))
_spec = importlib.util.spec_from_file_location(
    "make_tables", SCRIPTS / "make_tables.py"
)
mt = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(mt)


def _columns(line: str) -> int:
    """Columns a body or header line spans (``\\multicolumn`` counted)."""
    spans = [int(n) for n in re.findall(r"\\multicolumn\{(\d+)\}", line)]
    line = re.sub(
        r"\\begin\{tabular\}.*?\\end\{tabular\}", "X", line
    )  # stacked headers
    cells = line.removesuffix(r" \\").split(" & ")
    return len(cells) + sum(n - 1 for n in spans)


def _check_shape(tex: str) -> None:
    """Every row of the ``tabular`` has as many columns as declared."""
    align = re.match(r"\\begin\{tabular\}\{@\{\}(\w+)@\{\}\}", tex).group(1)
    for line in tex.splitlines():
        if line.endswith(r" \\"):
            assert _columns(line) == len(align), line


# --------------------------------------------------------------------------
# formatting


def test_num_uses_a_minus_sign_and_no_negative_zero():
    assert mt.num(-0.0361) == "$-$0.036"
    assert mt.num(-0.0001) == "0.000"
    assert mt.num(0.0, sign=True) == "+0.000"


def test_signed_values_keep_their_sign_when_they_round_to_zero():
    # an interval that excludes zero must not print as one that touches it
    assert mt.num(-0.0002, sign=True) == "$-$0.000"
    assert mt.num(0.0001, sign=True) == "+0.000"
    assert mt.fmt_delta(-0.004, -0.0078, -0.0002) == "$-$0.004 [$-$0.008, $-$0.000]"
    assert mt.num(0.0361, sign=True) == "+0.036"
    assert mt.num(12.345, digits=1) == "12.3"


def test_fmt_and_fmt_delta():
    assert mt.fmt(0.85, 0.05) == "0.850 $\\pm$ 0.050"
    assert mt.fmt(0.85) == "0.850"  # spread undefined (one seed)
    assert mt.fmt(np.nan, 0.1) == "--"
    assert mt.fmt_delta(0.02, -0.01, 0.05) == "+0.020 [$-$0.010, +0.050]"
    assert mt.fmt_delta(0.02, np.nan, np.nan) == "+0.020"
    assert mt.fmt_delta(np.nan, 0.0, 1.0) == "--"


def test_tabular_layout():
    tex = mt.tabular(
        ["A", "B", "C"],
        [mt.group_header("block", 3), ["1", "2", "3"], ["4", "5", "6"]],
        "lcc",
        group_breaks=[0, 2],
        spans=[("", 1), ("Both", 2)],
    )
    lines = tex.splitlines()
    assert lines[0] == r"\begin{tabular}{@{}lcc@{}}"
    assert r"\multicolumn{2}{c}{Both}" in tex and r"\cmidrule(lr){2-3}" in tex
    assert lines.count(r"\midrule") == 2  # after the header, before row 2
    assert r"\multicolumn{3}{@{}l}{block} \\" in lines
    _check_shape(tex)


def test_spans_must_cover_the_header():
    with pytest.raises(ValueError):
        mt.tabular(["A", "B"], [["1", "2"]], spans=[("x", 1)])


# --------------------------------------------------------------------------
# numbers equal the outputs


def _detection(tmp_path: Path) -> Path:
    rows = []
    for seed, auc, recall in ((1, 0.80, 0.50), (2, 0.90, 0.70)):
        for level in (0.1, 0.4):
            for cohort in ("real", "synthetic"):
                rows.append(
                    {
                        "seed": seed,
                        "method": "HIF",
                        "cohort": cohort,
                        "kind": "error",
                        "corruption": "marginal_resampling",
                        "level": level,
                        "roc_auc": auc if level == 0.4 else 0.6,
                        "recall": recall,
                        "f1": 0.5,
                        "attribution_accuracy": 0.9,
                        "attribution_random": 0.25,
                    }
                )
    pd.DataFrame(rows).to_csv(tmp_path / "detection_census_acs_raw.csv", index=False)
    return tmp_path


def test_detection_cells_are_mean_and_sem_over_seeds(tmp_path):
    tex = mt.table_detection(_detection(tmp_path), "census_acs")
    _check_shape(tex)
    hif = next(line for line in tex.splitlines() if "& HIF &" in line)
    cells = hif.removesuffix(r" \\").split(" & ")
    # ROC-AUC 10%, ROC-AUC 40%, recall 10%, recall 40%
    assert cells[2] == mt.fmt(0.6, 0.0)
    assert cells[3] == mt.fmt(
        0.85, 0.05
    )  # mean of 0.80 and 0.90; SEM = SD / sqrt(2) = 0.05
    assert cells[4] == cells[5] == mt.fmt(0.6, 0.1)
    assert hif.startswith("Marginal resampling & HIF")


def test_attribution_has_a_random_row_per_error_type(tmp_path):
    tex = mt.table_attribution(_detection(tmp_path), "census_acs")
    _check_shape(tex)
    assert r" & Random column & 0.250 & 0.250 \\" in tex


def test_identity_layers_count_a_missing_layer_as_zero(tmp_path):
    pd.DataFrame(
        [
            {
                "dataset": "credit",
                "generator": "ctgan",
                "seed": 1,
                "method": "HIF",
                "hif_caught_lse": 3,
                "hif_caught_nic": 1,
                "hif_caught_rules": np.nan,
            },
            {
                "dataset": "credit",
                "generator": "ctgan",
                "seed": 2,
                "method": "HIF",
                "hif_caught_lse": np.nan,
                "hif_caught_nic": 2,
                "hif_caught_rules": 2,
            },
            {
                "dataset": "credit",
                "generator": "ctgan",
                "seed": 1,
                "method": "LOF",
                "hif_caught_lse": np.nan,
                "hif_caught_nic": np.nan,
                "hif_caught_rules": np.nan,
            },
        ]
    ).to_csv(tmp_path / "identity_verification_raw.csv", index=False)
    tex = mt.table_identity_layers(tmp_path)
    _check_shape(tex)
    # shares: seed 1 (0.75, 0.25, 0), seed 2 (0, 0.5, 0.5)
    expected = [mt.fmt(0.375, 0.375), mt.fmt(0.375, 0.125), mt.fmt(0.25, 0.25)]
    assert f"Credit & CTGAN & {' & '.join(expected)} \\\\" in tex


def test_identity_hif_has_one_row_per_generator_and_a_column_group_per_dataset(
    tmp_path,
):
    rows = []
    for dataset in ("online_purchases", "supermarket_sales"):
        for generator in ("gaussian", "ctgan"):
            for seed, recall in ((1, 0.4), (2, 0.6)):
                for method in ("HIF", "Long et al. rules"):
                    rows.append(
                        {
                            "dataset": dataset,
                            "generator": generator,
                            "seed": seed,
                            "method": method,
                            "violation_rate": 0.9,
                            "recall_violating": recall if method == "HIF" else 1.0,
                            "spearman_severity": 0.3,
                        }
                    )
    pd.DataFrame(rows).to_csv(tmp_path / "identity_verification_raw.csv", index=False)
    tex = mt.table_identity_hif(tmp_path)
    _check_shape(tex)
    assert "\\multicolumn{3}{c}{Online Purchases}" in tex
    assert "\\multicolumn{3}{c}{Supermarket Sales}" in tex
    cells = [mt.fmt(0.9, 0.0), mt.fmt(0.5, 0.1), mt.fmt(0.3, 0.0)] * 2
    assert f"CTGAN & {' & '.join(cells)} \\\\" in tex
    # HIF only: the rule checks' recall of 1 never appears
    assert mt.fmt(1.0, 0.0) not in tex
    assert tex.count("\\\\\n") == 2 + 2  # span line, header, two generators


def test_leakage_free_differences_are_paired_per_seed(tmp_path):
    d = tmp_path / "leakage_free"
    d.mkdir()
    pd.DataFrame(
        {
            "seed": [1, 2, 3],
            "f1_real": 0.9,
            "f1_full": [0.50, 0.60, 0.70],
            "f1_hif": [0.55, 0.66, 0.77],  # +0.05, +0.06, +0.07
            "f1_random_hif": [0.5, 0.6, 0.7],
            "retention_hif_pct": 80.0,
            "f1_rules": [0.5, 0.6, 0.7],
            "f1_random_rules": [0.5, 0.6, 0.7],
            "retention_rules_pct": 90.0,
        }
    ).to_csv(d / "leakage_free_census_acs_ctgan_household_income_raw.csv", index=False)
    tex = mt.table_leakage_free(tmp_path, [("census_acs", "household_income", "ctgan")])
    _check_shape(tex)
    hif = next(line for line in tex.splitlines() if line.startswith("HIF filter"))
    half = 0.01 / np.sqrt(3) * 4.302653  # t(0.975, 2)
    assert mt.fmt_delta(0.06, 0.06 - half, 0.06 + half) in hif
    assert "Mined-rule filter & 90.0 $\\pm$ 0.0 &" in tex


def test_leakage_free_gives_a_shared_real_reference_once(tmp_path):
    d = tmp_path / "leakage_free"
    d.mkdir()
    for generator in ("ctgan", "vine"):
        pd.DataFrame(
            {
                "seed": [1, 2],
                "f1_real": [0.9, 0.8],
                "f1_full": [0.5, 0.6],
                "f1_hif": [0.6, 0.7],
                "f1_random_hif": [0.5, 0.6],
                "retention_hif_pct": 80.0,
                "f1_rules": [0.5, 0.6],
                "f1_random_rules": [0.5, 0.6],
                "retention_rules_pct": 90.0,
            }
        ).to_csv(
            d / f"leakage_free_census_acs_{generator}_household_income_raw.csv",
            index=False,
        )
    configs = [("census_acs", "household_income", g) for g in ("ctgan", "vine")]
    tex = mt.table_leakage_free(tmp_path, configs)
    _check_shape(tex)
    assert tex.count("Real training records") == 1
    lines = tex.splitlines()
    assert lines.index(next(x for x in lines if x.startswith("Real"))) < lines.index(
        next(x for x in lines if "CTGAN" in x)
    )


def test_label_noise_gives_one_row_per_generator(tmp_path):
    d = tmp_path / "leakage_free"
    d.mkdir()
    pd.DataFrame(
        {
            "dataset": "census_acs",
            "generator": ["ctgan"] * 3,
            "seed": [1, 2, 3],
            "f1_full": [0.4, 0.5, 0.6],
            "f1_hif": [0.8, 0.8, 0.8],
            "retention_hif_pct": 5.0,
            "f1_label_model": [0.9, 0.9, 0.9],
            "retention_label_model_pct": 50.0,
        }
    ).to_csv(d / "leakage_free_label_noise_raw.csv", index=False)
    tex = mt.table_label_noise(tmp_path)
    _check_shape(tex)
    rows = [x for x in tex.splitlines() if x.startswith("CTGAN")]
    assert len(rows) == 1
    assert "Unfiltered" not in tex and "HIF &" not in tex
    assert (
        mt.fmt_delta(
            0.4, 0.4 - 0.1 / np.sqrt(3) * 4.302653, 0.4 + 0.1 / np.sqrt(3) * 4.302653
        )
        in rows[0]
    )


def test_genuine_flags_shares_of_hif_layers(tmp_path):
    pd.DataFrame(
        [
            {
                "seed": 1,
                "method": "HIF",
                "frr": 0.04,
                "hif_flags_lse": 2,
                "hif_flags_nic": 1,
                "hif_flags_rules": 1,
            },
            {
                "seed": 2,
                "method": "HIF",
                "frr": 0.06,
                "hif_flags_lse": 1,
                "hif_flags_nic": 1,
                "hif_flags_rules": None,  # written empty when the layer flagged none
            },
            {"seed": 1, "method": "LOF", "frr": 0.05},
            {"seed": 2, "method": "LOF", "frr": 0.05},
        ]
    ).to_csv(tmp_path / "detection_census_acs_genuine_frr.csv", index=False)
    tex = mt.table_genuine_flags(tmp_path, ["census_acs", "online_purchases"])
    _check_shape(tex)
    assert "& Census ACS \\\\" in tex and "Online" not in tex  # absent dataset left out
    assert f"HIF & {mt.fmt(0.05, 0.01)} \\\\" in tex
    assert f"HIF flags from LSE & {mt.fmt(0.5, 0.0)} \\\\" in tex
    # an empty count is 0, so the rules share averages 0.25 and 0, not 0.25 alone
    assert f"HIF flags from Rules & {mt.fmt(0.125, 0.125)} \\\\" in tex


def test_target_sweep_one_row_per_target_with_hub_seeds(tmp_path):
    (tmp_path / "leakage_free").mkdir()
    pd.DataFrame(
        [
            {
                "dataset": "census_acs",
                "generator": "ctgan",
                "seed": seed,
                "target": "tenure",
                "target_is_hub": seed == 1,  # a hub in one seed of two
                "retention_pct": 5.0,
                "f1_full": 0.4,
                "f1_hif": 0.5,
            }
            for seed in (1, 2)
        ]
    ).to_csv(tmp_path / "leakage_free" / "leakage_free_target_sweep_raw.csv")
    tex = mt.table_target_sweep(tmp_path)
    _check_shape(tex)
    assert tex.count("tenure") == 1
    assert "Census ACS & CTGAN & tenure & 1/2 &" in tex


def test_threshold_retention_is_already_a_percentage(tmp_path):
    pd.DataFrame(
        [
            {
                "seed": s,
                "target_frr": 0.05,
                "retention": 4.5,
                "full_f1": 0.4,
                "filtered_f1": 0.8,
            }
            for s in (1, 2)
        ]
    ).to_csv(tmp_path / "threshold_utility_sensitivity_raw.csv")
    tex = mt.table_threshold(tmp_path)
    _check_shape(tex)
    assert "0.05 & 4.5 $\\pm$ 0.0 &" in tex


def test_sample_complexity_one_row_per_dataset(tmp_path):
    pd.DataFrame(
        [
            {
                "dataset": "adult",
                "n_rows": 2000,
                "median_n_cell": 215.5,
                "min_n_cell": 1.0,
                "median_eps_cell": 0.2581,
                "worst_eps_cell": 1.0,
                "eps_joint": 0.1489,
            },
        ]
    ).to_csv(tmp_path / "sample_complexity_bounds.csv", index=False)
    tex = mt.table_sample_complexity(tmp_path)
    _check_shape(tex)
    assert "Adult & 2,000 & 215.5 & 1 & 0.258 & 1.000 & 0.149 \\\\" in tex


# --------------------------------------------------------------------------
# missing and malformed inputs


def _run(tmp_path, monkeypatch) -> tuple[int, list[str]]:
    dest = tmp_path / "tables"
    monkeypatch.setattr(
        sys, "argv", ["make_tables", "--outputs", str(tmp_path), "--dest", str(dest)]
    )
    status = mt.main()
    return status, sorted(p.stem for p in dest.iterdir())


def test_missing_inputs_are_skipped(tmp_path, capsys, monkeypatch):
    assert all(tex is None for tex in mt.all_tables(tmp_path).values())
    status, written = _run(tmp_path, monkeypatch)
    assert status == 0 and written == []
    assert "skipped (inputs missing)" in capsys.readouterr().out


def test_a_malformed_input_fails_loudly_without_stopping_the_rest(
    tmp_path, capsys, monkeypatch
):
    _detection(tmp_path)  # has no pr_auc column
    status, written = _run(tmp_path, monkeypatch)
    assert status == 1
    assert "detection_census_acs_prauc (KeyError" in capsys.readouterr().err
    assert {
        "detection_census_acs",
        "detection_census_acs_f1",
        "attribution_census_acs",
    } <= set(written)
    assert "detection_census_acs_prauc" not in written and "architecture" not in written


def test_architecture_has_held_out_and_training_real_rows(tmp_path):
    pd.DataFrame(
        [
            {
                "seed": s,
                "dataset": "adult",
                "generator": "tvae",
                "ks_complement": 0.9,
                "association_similarity": 0.85,
                "alpha_precision": 0.8,
                "beta_recall": 0.4,
                "hif_score": 0.99,
            }
            for s in (1, 2)
        ]
    ).to_csv(tmp_path / "full_benchmark.csv", index=False)
    pd.DataFrame(
        [
            {"seed": s, "dataset": "adult", "split": split, "hif_score": v}
            for s in (1, 2)
            for split, v in (("held_out", 0.957), ("replay_train", 0.990))
        ]
    ).to_csv(tmp_path / "real_data_reference_raw.csv", index=False)
    lines = mt.table_architecture(tmp_path).splitlines()
    held = next(i for i, x in enumerate(lines) if x.startswith(" & Real (held out)"))
    assert lines[held + 1].startswith(" & Real (training)")
    assert "0.990" in lines[held + 1]


def test_identity_tables_per_dataset(tmp_path):
    pd.DataFrame(
        [
            {
                "seed": s,
                "dataset": d,
                "generator": "ctgan",
                "method": "HIF",
                "n_rows": 500,
                "violation_rate": 1.0,
                "recall_violating": 0.9,
                "flag_rate_satisfying": np.nan,
                "precision": 1.0,
                "roc_auc": np.nan,
                "spearman_severity": 0.1,
            }
            for s in (1, 2)
            for d in ("online_purchases", "supermarket_sales")
        ]
    ).to_csv(tmp_path / "identity_verification_raw.csv", index=False)
    online = mt.TABLES["identity_all_online_purchases"](tmp_path)
    assert "Online Purchases, CTGAN" in online and "Supermarket" not in online
    assert mt.table_identity(tmp_path, datasets=["census_acs"]) is None


def test_rule_stats_summarise_rules_per_dataset(tmp_path):
    pd.DataFrame(
        {
            "dataset": ["adult"] * 4,
            "seed": [1, 1, 2, 2],
            "support": [0.01, 0.02, 0.03, 0.05],
            "holdout_matches": [0, 2, 4, 10],
            "holdout_confidence": [1.0, 1.0, 0.8, 0.5],
        }
    ).to_csv(tmp_path / "rule_calibration_rules.csv", index=False)
    tex = mt.table_rule_stats(tmp_path)
    _check_shape(tex)
    row = next(x for x in tex.splitlines() if x.startswith("Adult"))
    assert row == (
        r"Adult & 4 & 0.025 [0.010, 0.050] & 3 [0, 10] & 0.90 [0.50, 1.00] & 0.50 \\"
    )


def test_an_empty_span_over_several_columns_keeps_the_header_aligned():
    tex = mt.tabular(
        ["A", "B", "C"], [["1", "2", "3"]], "lcc", spans=[("", 2), ("C", 1)]
    )
    _check_shape(tex)
    assert r" &  & C \\" in tex.splitlines()


def _identity_detail_summary(tmp_path):
    seeds = pd.DataFrame(
        {
            "dataset": ["supermarket_sales"] * 4,
            "generator": ["vine", "vine", "gaussian", "gaussian"],
            "seed": [42, 43, 42, 43],
            "recall": [0.8, 0.6, 0.5, 0.5],
            "attribution": [0.2, 0.4, 0.9, 1.0],
            "attribution_chance": [0.25, 0.25, 0.3, 0.3],
            **{f"recall_size{k}": [0.5, 0.7, np.nan, np.nan] for k in range(4)},
            "pairing_rate": [0.7, 0.6, 0.0, 0.0],
            "pairing_recall": [1.0, 0.9, np.nan, np.nan],
            "pairing_attribution": [0.9, 0.9, np.nan, np.nan],
            **{
                f"pairing_auc_{k}": [0.9, 0.8, np.nan, np.nan]
                for k in ("hif", "lse", "nic", "rules")
            },
        }
    )
    metrics = [c for c in seeds if c not in {"dataset", "generator", "seed"}]
    mt.seed_summary(seeds, ["dataset", "generator"], metrics).to_csv(
        tmp_path / "identity_violation_detail_summary.csv", index=False
    )


def test_identity_size_rows_and_suppressed_cells(tmp_path):
    _identity_detail_summary(tmp_path)
    tex = mt.table_identity_size(tmp_path)
    _check_shape(tex)
    vine = next(x for x in tex.splitlines() if "Vine copula" in x)
    assert vine.startswith(" & Vine copula & 0.600 $\\pm$ 0.100")
    assert vine.endswith("0.700 $\\pm$ 0.100 & 0.300 $\\pm$ 0.100 & 0.25 \\\\")
    gauss = next(x for x in tex.splitlines() if "Gaussian copula" in x)
    assert gauss.count("--") == 4  # every size bin left out


def test_pairing_reports_layer_aucs(tmp_path):
    _identity_detail_summary(tmp_path)
    tex = mt.table_pairing(tmp_path)
    _check_shape(tex)
    vine = next(x for x in tex.splitlines() if x.startswith("Vine copula"))
    assert vine.count("0.850 $\\pm$ 0.050") == 4


def test_fidelity_correlation_intervals_only_over_many_cells(tmp_path):
    pd.DataFrame(
        {
            "scope": ["all"] * 3 + ["within adult"] * 3,
            "metric": list(mt.CORRELATION_METRICS) * 2,
            "n_cells": [25] * 3 + [5] * 3,
            "spearman_rho": [0.44, 0.39, 0.40, 0.3, 0.8, -0.4],
            "ci_low": [0.1, -0.02, -0.04, np.nan, np.nan, np.nan],
            "ci_high": [0.68, 0.67, 0.73, np.nan, np.nan, np.nan],
        }
    ).to_csv(tmp_path / "fidelity_integrity_correlation.csv", index=False)
    tex = mt.table_fidelity_correlation(tmp_path)
    _check_shape(tex)
    lines = tex.splitlines()
    assert (
        r"All cells (25) & 0.44 [0.10, 0.68] & 0.39 [$-$0.02, 0.67] & 0.40 [$-$0.04, 0.73] \\"
        in lines
    )
    assert r"Within Adult (5) & 0.30 & 0.80 & $-$0.40 \\" in lines


def test_detection_paired_one_row_per_error_and_level(tmp_path):
    rows = []
    for error in mt.ERROR_LABELS:
        for level in (0.1, 0.4):
            for b in mt.PAIRED_BASELINES:
                rows.append(
                    {
                        "dataset": "census_acs",
                        "corruption": error,
                        "level": level,
                        "baseline": b,
                        "metric": "roc_auc",
                        "n_seeds": 5,
                        "mean": -0.012,
                        "ci_low": -0.019,
                        "ci_high": -0.005,
                    }
                )
    pd.DataFrame(rows).to_csv(
        tmp_path / "detection_paired_differences.csv", index=False
    )
    tex = mt.table_detection_paired(tmp_path)
    _check_shape(tex)
    body = [
        x
        for x in tex.splitlines()
        if "artefact" in x or "swap" in x or "resampling" in x
    ]
    assert len(body) == 6
    assert body[0].startswith(
        "Census ACS & Marginal resampling & 10\\% & $-$0.012 [$-$0.019, $-$0.005]"
    )


def test_calibration_conditional_row(tmp_path):
    pd.DataFrame(
        [
            {
                "experiment": "detection",
                "dataset": "online_purchases",
                "n_cal": 133,
                "n_eval": 133,
                "k": 6,
                "attainable": 0.0448,
                "beta_q025": 0.0167,
                "beta_q975": 0.0856,
                "measured_q025": 0.0075,
                "measured_q975": 0.1053,
                "n_seeds": 5,
                "frr_mean": 0.0496,
                "frr_min": 0.0301,
                "frr_max": 0.0752,
                "share_seeds_in_range": 1.0,
            }
        ]
    ).to_csv(tmp_path / "calibration_conditional.csv", index=False)
    tex = mt.table_calibration_conditional(tmp_path)
    _check_shape(tex)
    assert (
        r"Detection & Online Purchases & 133 & 6 & 0.045 & 0.017--0.086 & 133 & "
        r"0.007--0.105 & 0.050 & 0.030--0.075 & 5/5 \\"
    ) in tex.splitlines()


def test_identity_satisfying_cells_need_ten_rows():
    raw = pd.DataFrame(
        {
            "n_rows": [100, 100],
            "violation_rate": [0.95, 0.5],
            "flag_rate_satisfying": [0.4, 0.1],
            "roc_auc": [0.3, 0.9],
        }
    )
    out = mt.few_satisfying_left_out(raw)
    assert np.isnan(out["roc_auc"][0]) and np.isnan(out["flag_rate_satisfying"][0])
    assert out["roc_auc"][1] == 0.9


def test_identity_paired_one_row_per_generator(tmp_path):
    rows = [
        {
            "dataset": d,
            "generator": g,
            "baseline": b,
            "metric": m,
            "n_seeds": 5,
            "mean": 0.3,
            "ci_low": 0.1,
            "ci_high": 0.5,
        }
        for d in ("online_purchases", "supermarket_sales")
        for g in ("vine", "gaussian")
        for b in mt.PAIRED_BASELINES
        for m in ("recall", "roc_auc")
    ]
    pd.DataFrame(rows).to_csv(tmp_path / "identity_paired_differences.csv", index=False)
    tex = mt.table_identity_paired(tmp_path)
    _check_shape(tex)
    body = [x for x in tex.splitlines() if "copula" in x]
    assert len(body) == 4 and body[0].startswith("Online Purchases & Gaussian copula")
    assert body[0].count("+0.300 [+0.100, +0.500]") == len(mt.PAIRED_BASELINES)
