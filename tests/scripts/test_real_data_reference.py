"""Script 14: real-data reference rows of Table 1."""

import importlib.util
import sys
from pathlib import Path

SCRIPTS = Path(__file__).resolve().parents[2] / "scripts"
sys.path.insert(0, str(SCRIPTS))
_spec = importlib.util.spec_from_file_location(
    "real_data_reference", SCRIPTS / "14_real_data_reference.py"
)
mod = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(mod)


def test_utility_datasets_use_table_1s_train_and_test_split():
    from _exp_utils import benchmark_cohort

    train, test = mod.split("census_acs", 42)
    table1_train, table1_test, _ = benchmark_cohort("census_acs", mod.N_ROWS, 42)
    assert train.equals(table1_train.reset_index(drop=True))
    assert test.equals(table1_test.reset_index(drop=True))


def test_other_datasets_hold_out_a_fifth_of_table_1s_rows():
    from _exp_utils import benchmark_cohort

    train, test = mod.split("online_purchases", 42)
    rows, _, _ = benchmark_cohort("online_purchases", mod.N_ROWS, 42)
    assert len(train) + len(test) == len(rows)
    assert len(test) == round(0.2 * len(rows))
    joined = (
        train.astype(str).agg("|".join, axis=1).tolist()
        + test.astype(str).agg("|".join, axis=1).tolist()
    )
    assert sorted(joined) == sorted(rows.astype(str).agg("|".join, axis=1))
    assert not mod.split("online_purchases", 43)[1].equals(test)  # seed matters
