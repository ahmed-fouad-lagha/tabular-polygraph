"""Long et al. (2025) row-level rule checks."""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts"))

from _baselines import CalibratedDetector  # noqa: E402
from _baselines.rules import (  # noqa: E402
    RULE_SETS,
    Identity,
    LongRulesDetector,
    RuleSet,
)


@pytest.mark.parametrize("dataset", sorted(RULE_SETS))
def test_every_rule_holds_on_every_real_row(dataset):
    """A rule real data breaks would only produce false rejections."""
    from _exp_utils import full_cohort

    try:
        real = full_cohort(dataset, 10**6, 42)
    except (FileNotFoundError, ValueError) as exc:
        pytest.skip(str(exc))
    det = LongRulesDetector.for_dataset(dataset).fit(real)
    assert det.score(real).max() == 0.0


def test_rule_sets_cover_the_benchmarks():
    from _exp_utils import BENCHMARK_DATASETS

    assert set(RULE_SETS) == set(BENCHMARK_DATASETS)
    assert RULE_SETS["supermarket_sales"].identities
    assert RULE_SETS["online_purchases"].identities
    for empty in ("adult", "credit", "census_acs"):
        assert not RULE_SETS[empty].groups and not RULE_SETS[empty].identities


TOY = RuleSet(
    groups=(("city", "country"),),
    identities=(
        Identity("total", ("price", "qty"), lambda d: d["price"] * d["qty"], "t"),
    ),
)


def _toy(n=40):
    return pd.DataFrame(
        {
            "city": ["Paris", "Lyon"] * (n // 2),
            "country": ["FR", "FR"] * (n // 2),
            "price": np.linspace(1.0, 10.0, n),
            "qty": [2] * n,
        }
    ).assign(total=lambda d: d["price"] * d["qty"])


def test_identity_uses_the_relative_tolerance():
    det = LongRulesDetector(TOY).fit(_toy())
    rows = _toy(4)
    rows.loc[1, "total"] *= 1 + 5e-4  # within 1e-3
    rows.loc[2, "total"] *= 1 + 2e-3  # outside
    np.testing.assert_array_equal(det.score(rows) > 0, [False, False, True, False])


def test_hierarchy_accepts_only_tuples_seen_in_training():
    det = LongRulesDetector(TOY).fit(_toy())
    rows = _toy(4)
    rows.loc[0, "country"] = "DE"  # (Paris, DE) never seen
    rows.loc[1, "city"] = "Nice"  # (Nice, FR) never seen either
    np.testing.assert_array_equal(det.score(rows) > 0, [True, True, False, False])


def test_score_is_the_share_of_violated_checks_and_attribution_adds_up():
    det = LongRulesDetector(TOY).fit(_toy())
    rows = _toy(2)
    rows.loc[0, ["country", "total"]] = ["DE", -1.0]  # both checks fail
    rows.loc[1, "total"] = -1.0  # one of two checks fails
    np.testing.assert_allclose(det.score(rows), [1.0, 0.5])
    attribution = det.attribute(rows)
    np.testing.assert_allclose(attribution.sum(axis=1), det.score(rows))
    # the identity's 1/2 is split over total, price, qty
    assert attribution.loc[1, "total"] == pytest.approx(1 / 6)
    assert attribution.loc[1, "city"] == 0.0


def test_dataset_without_rules_never_flags():
    real = _toy()
    cal = CalibratedDetector(LongRulesDetector(RuleSet())).fit(real, real)
    assert not cal.flags(_toy(10).assign(total=-5.0), 0.05).any()


def test_violating_rows_are_flagged_at_any_target_rate():
    real = _toy(200)
    cal = CalibratedDetector(LongRulesDetector(TOY)).fit(
        real.iloc[:100], real.iloc[100:]
    )
    rows = _toy(10)
    rows.loc[:4, "total"] = 0.0
    np.testing.assert_array_equal(cal.flags(rows, 0.05), [True] * 5 + [False] * 5)


def test_missing_rule_columns_are_an_error():
    with pytest.raises(KeyError, match="rule columns missing"):
        LongRulesDetector(TOY).fit(_toy().drop(columns="qty"))
