import numpy as np
import pandas as pd

from tabular_polygraph.fidelity.hif import mine_implication_rules, rule_violation_score


def test_mine_rules_numeric_quantization():
    df = pd.DataFrame({"A": np.linspace(0, 100, 100), "B": ["x", "y"] * 50})
    rules = mine_implication_rules(
        df, columns=["A", "B"], min_confidence=0.1, min_support=0.01
    )
    assert any(
        "A" in r["antecedent_repr"] or r["consequent_feature"] == "A" for r in rules
    )


def test_mine_implication_rules():
    df = pd.DataFrame({"A": ["x", "x", "y", "y"] * 25, "B": ["1", "1", "2", "2"] * 25})
    rules = mine_implication_rules(
        df, columns=["A", "B"], min_confidence=0.9, min_support=0.1
    )
    assert len(rules) > 0
    assert rules[0]["confidence"] >= 0.9


def test_rule_violation_score_penalizes_corruption():
    real = pd.DataFrame(
        {
            "state": ["CA", "CA", "TX", "TX", "NY", "NY"] * 40,
            "county": ["001", "001", "005", "005", "003", "003"] * 40,
            "segment": ["urban", "urban", "rural", "rural", "urban", "urban"] * 40,
        }
    )

    clean = real.sample(frac=1.0, random_state=10).reset_index(drop=True)
    bad = clean.copy()
    bad.loc[:79, "county"] = "999"

    clean_rules = rule_violation_score(
        real, clean, columns=["state", "county", "segment"]
    )
    bad_rules = rule_violation_score(real, bad, columns=["state", "county", "segment"])

    assert clean_rules["num_rules_mined"] > 0
    assert clean_rules["rule_violation_rate"] < bad_rules["rule_violation_rate"]
    assert clean_rules["total_rule_hits"] < bad_rules["total_rule_hits"]
    assert (
        clean_rules["num_rows_with_violations"] < bad_rules["num_rows_with_violations"]
    )


def _structured(n=400, seed=0):
    import numpy as np

    rng = np.random.default_rng(seed)
    a = rng.choice(["a0", "a1", "a2"], n)
    b = np.where(a == "a0", "b0", rng.choice(["b1", "b2"], n))  # a0 -> b0
    c = rng.choice(["c0", "c1"], n)
    d = np.where((b == "b1") & (c == "c1"), "d1", rng.choice(["d0", "d1", "d2"], n))
    return pd.DataFrame({"a": a, "b": b, "c": c, "d": d})


def _brute_force_rules(df, min_conf, min_count, min_lift, max_ant):
    import itertools

    import numpy as np

    n = len(df)
    items = [(c, v) for c in df.columns for v in sorted(df[c].unique())]
    mask = {it: (df[it[0]] == it[1]).to_numpy() for it in items}

    def count(itemset):
        return int(np.logical_and.reduce([mask[i] for i in itemset]).sum())

    valid = {}
    for k in range(2, max_ant + 2):
        for cand in itertools.combinations(items, k):
            if len({c for c, _ in cand}) < k:
                continue
            cnt = count(cand)
            if cnt < min_count:
                continue
            for cons in cand:
                ant = tuple(i for i in cand if i != cons)
                if count(ant) < min_count:
                    continue
                conf = cnt / count(ant)
                lift = conf / (count((cons,)) / n)
                if conf >= min_conf and lift >= min_lift:
                    valid[(ant, cons)] = True
    return {
        (ant, cons)
        for ant, cons in valid
        if not any(
            (sub, cons) in valid
            for size in range(1, len(ant))
            for sub in itertools.combinations(ant, size)
        )
    }


def test_miner_matches_brute_force_exactly():
    df = _structured()
    rules = mine_implication_rules(
        df,
        list(df.columns),
        min_confidence=0.9,
        min_support=0.02,
        max_rules=10_000,
        min_lift=1.0,
        max_antecedents=2,
        pre_binned=True,
    )
    got = {
        (
            tuple((a["feature"], a["value"]) for a in r["antecedents"]),
            (r["consequent_feature"], r["consequent_value"]),
        )
        for r in rules
    }
    expected = _brute_force_rules(df, 0.9, 8, 1.0, 2)
    assert got == expected and len(got) > 0


def test_miner_is_deterministic_and_order_invariant():
    df = _structured(seed=1)
    kw = {
        "min_confidence": 0.9,
        "min_support": 0.02,
        "max_rules": 50,
        "pre_binned": True,
    }
    first = mine_implication_rules(df, list(df.columns), **kw)
    shuffled = df.sample(frac=1, random_state=3).reset_index(drop=True)
    assert mine_implication_rules(shuffled, list(df.columns), **kw) == first


def test_redundant_longer_antecedents_are_dropped():
    df = _structured(seed=2)
    rules = mine_implication_rules(
        df,
        list(df.columns),
        min_confidence=0.9,
        min_support=0.02,
        max_rules=10_000,
        pre_binned=True,
    )
    reprs = {(r["antecedent_repr"], r["consequent_feature"]) for r in rules}
    assert ("a=a0", "b") in reprs  # the minimal rule a0 -> b0
    assert not any(
        "a=a0" in ant and " & " in ant and cons == "b" for ant, cons in reprs
    )
