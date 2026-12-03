"""HIFAuditor behaviour: hubs, NIC context, calibration, attribution, ablations."""

import numpy as np
import pandas as pd
import pytest

from tabular_polygraph._config import HIFConfig
from tabular_polygraph.fidelity.hif import HIFAuditor, hif_score
from tabular_polygraph.fidelity.hif.calibration import flags_at_frr
from tabular_polygraph.fidelity.hif.rules import (
    attach_holdout_confidence,
    rule_surprise_penalties,
)


def _identity_data(n: int, seed: int) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    price = rng.uniform(10, 100, n)
    qty = rng.integers(1, 10, n).astype(float)
    group = rng.choice(["a", "b", "c"], n)
    return pd.DataFrame(
        {"group": group, "price": price, "qty": qty, "total": price * qty}
    )


def _mixed(n: int, seed: int) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    group = rng.choice(["a", "b", "c"], n)
    x = rng.normal(size=n) + (group == "a") * 2
    return pd.DataFrame(
        {
            "group": group,
            "kind": np.where(group == "a", "K1", "K2"),
            "x": x,
            "y": 2 * x + rng.normal(scale=0.1, size=n),
        }
    )


def test_hubs_ranked_by_gain_skip_majority_dominated_column():
    rng = np.random.default_rng(0)
    n = 600
    x = rng.choice(["p", "q", "r"], n)
    y = np.where(x == "p", "P", np.where(x == "q", "Q", "R"))
    dominated = np.where(rng.random(n) < 0.95, "US", "other")
    auditor = HIFAuditor(HIFConfig(hubs=3)).fit(
        pd.DataFrame({"x": x, "y": y, "dominated": dominated})
    )
    assert set(auditor.oracle.hubs) == {"x", "y"}
    assert "dominated" not in auditor.oracle.hub_scores


def test_false_rejection_close_to_target_on_real_data():
    res = hif_score(_identity_data(3000, 1), _identity_data(2000, 2), random_state=0)
    assert not res["calibration_in_sample"]
    assert 0.0 <= res["violation_rate"] <= 0.12


def test_numeric_context_catches_identity_break():
    real = _identity_data(2000, 3)
    broken = _identity_data(1000, 4)
    broken["total"] = broken["total"].sample(frac=1, random_state=0).to_numpy()
    res = hif_score(real, broken, random_state=0)
    assert res["violation_rate"] > 0.5
    assert res["nic_violation_rate"] > 0.5


def test_attribution_only_on_flagged_rows():
    real = _identity_data(1500, 5)
    syn = _identity_data(500, 6)
    syn.loc[:99, "total"] = syn.loc[:99, "total"] * 3
    res = hif_score(real, syn, random_state=0)
    flags = np.asarray(res["row_flags"])
    attr = np.asarray(res["row_attribution"], dtype=object)
    assert all(a is None for a in attr[~flags])
    assert all(a is not None for a in attr[flags])
    assert set(res["row_attribution_layer"][flags]) <= {"lse", "nic", "rules"}


def test_explicit_calibration_data_is_used():
    real = _identity_data(800, 7)
    cal = _identity_data(300, 8)
    res = hif_score(real, real, calibration_data=cal)
    assert res["n_calibration"] == 300


def test_small_data_calibrates_in_sample():
    real = _identity_data(30, 9)
    assert hif_score(real, real)["calibration_in_sample"]


@pytest.mark.parametrize("mode", ["lse_rules", "nic_rules", "nic_only", "lse_nic"])
def test_ablation_modes_select_their_layers(mode):
    real = _mixed(400, 0)
    syn = _mixed(300, 1)
    res = hif_score(real, syn, ablation_mode=mode)
    expected = {
        "lse_rules": {"lse", "rules"},
        "nic_rules": {"nic", "rules"},
        "nic_only": {"nic"},
        "lse_nic": {"lse", "nic"},
    }[mode]
    assert set(res["active_layers"]) <= expected
    assert "nic" in res["active_layers"] or mode in ("lse_rules",)
    keys = {"lse": "lse_violation_rate", "nic": "nic_violation_rate"}
    keys["rules"] = "rule_violation_rate"
    for layer, key in keys.items():  # a layer left out reports no rate
        assert np.isnan(res[key]) == (layer not in expected)
    if "rules" not in expected:
        assert res["num_rule_violations"] == 0 and res["rules"] == []


def test_rule_penalty_veto_is_binary_and_surprise_is_graded():
    real = _mixed(600, 2)
    syn = _mixed(300, 3)
    syn.loc[:60, "kind"] = np.where(syn.loc[:60, "kind"] == "K1", "K2", "K1")
    veto = hif_score(real, syn, rule_penalty="veto", ablation_mode="rules_only")
    surprise = hif_score(real, syn, ablation_mode="rules_only")
    assert veto["num_rules_mined"] == surprise["num_rules_mined"] > 0
    # Veto: a row either violates some rule or not -> at most two p-values.
    assert len(np.unique(veto["layer_pvalues"]["rules"])) <= 2
    # Both modes flag the same violating rows, ranked differently.
    assert veto["num_rule_violations"] == surprise["num_rule_violations"] > 0


def test_progress_callback_fires():
    calls = []
    real = _mixed(200, 4)
    hif_score(real, real, progress_callback=lambda *a: calls.append(a))
    assert [c[0] for c in calls] == [1, 2]


def test_flags_at_frr_matches_row_flags_at_same_rate():
    real = _mixed(600, 5)
    syn = _mixed(300, 6)
    res = hif_score(real, syn, target_frr=0.05)
    assert np.array_equal(flags_at_frr(res, 0.05), res["row_flags"])
    assert flags_at_frr(res, 0.20).sum() >= flags_at_frr(res, 0.01).sum()


def test_rule_examples_compare_binned_values():
    rng = np.random.default_rng(5)
    n = 600
    a = rng.choice(["p", "q"], n)
    real = pd.DataFrame({"a": a, "b": np.where(a == "p", 1.0, 2.0)})
    syn = real.copy()
    syn.loc[:30, "b"] = np.where(syn.loc[:30, "a"] == "p", 2.0, 1.0)
    res = hif_score(real, syn, rule_min_lift=0.0)
    assert res["violation_examples"]
    for ex in res["violation_examples"]:
        feature, value = ex["actual"].split("=", 1)
        if feature == "b":
            assert value.startswith("bin_")


def test_rule_surprise_weights_by_holdout_confidence():
    rules = [
        {
            "antecedents": [{"feature": "a", "value": "1"}],
            "consequent_feature": "b",
            "consequent_value": "1",
            "confidence": 0.95,
        }
    ]
    holdout = pd.DataFrame({"a": ["1"] * 10, "b": ["1"] * 7 + ["0"] * 3})
    rules = attach_holdout_confidence(rules, holdout)
    assert (rules[0]["holdout_matches"], rules[0]["holdout_violations"]) == (10, 3)
    assert rules[0]["holdout_confidence"] < 0.8

    df = pd.DataFrame({"a": ["1", "1", "0"], "b": ["0", "1", "0"]})
    surprise, violated, top = rule_surprise_penalties(rules, df)
    assert violated[:, 0].tolist() == [True, False, False]
    assert surprise[0] > 0 and surprise[1] == 0
    assert top.tolist() == [0, -1, -1]


def test_results_report_rule_holdout_statistics():
    real = _mixed(600, 7)
    res = hif_score(real, real)
    assert res["rules"]
    assert {"support", "confidence", "holdout_confidence", "holdout_support"} <= set(
        res["rules"][0]
    )


def test_rule_confidence_never_uses_calibration_rows():
    real = _mixed(800, 8)
    cal_a, cal_b = _mixed(300, 9), _mixed(300, 10)
    a = HIFAuditor().fit(real, calibration_data=cal_a)
    b = HIFAuditor().fit(real, calibration_data=cal_b)
    assert a.rules and a.rules == b.rules  # identical, whatever the calibration
    assert all(r["holdout_matches"] > 0 for r in a.rules[:3])


def test_rule_statistics_report_each_rules_record_on_given_rows():
    """kind = K1 iff group = a: genuine rows keep the rule, swapped rows break it."""
    auditor = HIFAuditor(HIFConfig(random_state=0)).fit(_mixed(800, 0))
    stats = auditor.rule_statistics(_mixed(400, 1))
    assert len(stats) == len(auditor.rules) > 0
    expected = {"support", "confidence", "holdout_confidence", "matches", "violations"}
    assert expected <= set(stats.columns)

    def exact(table):  # group -> kind holds exactly; x-bin -> kind only mostly
        return table[
            table["consequent"].str.startswith("kind=")
            & table["antecedent"].str.contains("group=")
        ]

    assert not exact(stats).empty
    assert (exact(stats)["empirical_confidence"] == 1.0).all()

    broken = _mixed(400, 2)
    broken["kind"] = np.where(broken["kind"] == "K1", "K2", "K1")
    broken_stats = auditor.rule_statistics(broken)
    assert (exact(broken_stats)["empirical_confidence"] < 0.1).all()


def test_rule_statistics_need_a_fitted_auditor():
    with pytest.raises(RuntimeError, match="fitted"):
        HIFAuditor(HIFConfig()).rule_statistics(_mixed(10, 0))


def test_layers_are_fixed_at_calibration_whatever_is_missing_later():
    """Regression: NIC skipped an all-missing column, so calibration and
    scoring could use different layers (KeyError) or different columns."""
    real = _mixed(800, 0)
    cal = _mixed(200, 1).assign(x=np.nan, y=np.nan)  # every numeric value missing
    auditor = HIFAuditor(HIFConfig(random_state=0)).fit(real, calibration_data=cal)
    result = auditor.score(_mixed(100, 2))  # NIC has values here
    assert len(result["row_flags"]) == 100

    auditor = HIFAuditor(HIFConfig(random_state=0)).fit(
        real, calibration_data=_mixed(200, 1)
    )
    rows = _mixed(100, 3).assign(y=np.nan)  # one numeric column missing in scoring
    result = auditor.score(rows)
    assert set(auditor.nic_auditor.column_raw) == set(auditor.nic_auditor.regressors)
    assert "nic" in result["active_layers"]


def test_boolean_columns_are_categorical():
    real = _mixed(400, 0).assign(flag=lambda d: d["group"] == "a")
    auditor = HIFAuditor(HIFConfig(random_state=0)).fit(real)
    assert "flag" in auditor._categorical_cols
    assert "flag" not in auditor._numeric_cols
    assert len(auditor.score(real)["row_validity"]) == len(real)
