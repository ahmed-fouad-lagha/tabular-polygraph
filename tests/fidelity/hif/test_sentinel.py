import pandas as pd

from tabular_polygraph.fidelity.hif import LogicalSentinelEnsemble


def test_lse_oracle_trains_and_audits():
    real = pd.DataFrame(
        {
            "a": ["X", "Y", "Z", "W"] * 50,
            "b": ["1", "2", "3", "4"] * 50,
            "c": ["M", "N", "O", "P"] * 50,
        }
    )
    syn = real.copy()
    syn.loc[0, "b"] = "99"

    oracle = LogicalSentinelEnsemble()
    oracle.fit(real)
    score, penalties, meta = oracle.audit(syn)

    assert len(penalties) == len(syn)
    assert penalties[0] > 0.0
    assert penalties[1] == 0.0


def test_lse_oracle_trains_and_audits_simple():
    df = pd.DataFrame(
        {
            "A": ["x", "x", "y", "y"] * 25,
            "B": ["1", "1", "2", "2"] * 25,
            "C": ["a", "b", "c", "d"] * 25,
        }
    )
    lse = LogicalSentinelEnsemble(top_n_hubs=2)
    lse.fit(df, hif_epochs=2, verbose=False)
    assert lse.is_trained
    score, penalties, meta = lse.audit(df)
    assert score >= 0


def test_feature_map_is_not_fooled_by_column_name_prefixes():
    from tabular_polygraph.fidelity.hif.sentinel import ManifoldEncoder

    df = pd.DataFrame({"age": ["a", "b"], "age_group": ["x", "y"]})
    enc = ManifoldEncoder()
    enc.fit(df)
    assert set(enc.feature_map["age"]).isdisjoint(enc.feature_map["age_group"])
    assert len(enc.feature_map["age"]) == 2


def test_feature_names_unique_when_labels_would_collide():
    from tabular_polygraph.fidelity.hif.sentinel import ManifoldEncoder

    # "a" + "b_c" and "a_b" + "c" both read "a_b_c" as label-based names.
    df = pd.DataFrame({"a": ["b_c", "z"], "a_b": ["c", "z"]})
    enc = ManifoldEncoder()
    enc.fit(df)
    assert len(set(enc.feature_names)) == len(enc.feature_names) == 4


def test_hub_sentinel_never_sees_its_own_column():
    import numpy as np

    from tabular_polygraph._config import HIFConfig
    from tabular_polygraph.fidelity.hif import HIFAuditor

    rng = np.random.default_rng(0)
    n = 600
    real = pd.DataFrame(
        {
            "age": rng.choice(["a", "b", "c"], n),
            "age_group": rng.choice(["x", "y", "z"], n),  # independent of age
            "k": rng.choice(["p", "q"], n),
        }
    )
    auditor = HIFAuditor(HIFConfig(hubs=3)).fit(real)
    # Independent columns: no hub may look perfectly predictable.
    assert all(g < 0.5 for g in auditor.oracle.hub_scores.values())
    for hub, clf in auditor.oracle.sentinels.items():
        own = set(auditor.oracle.encoder.feature_map[hub])
        assert own.isdisjoint(clf.feature_names_in_)


def test_independent_columns_are_not_selected_as_hubs():
    """Chance gains (~0.02-0.03 on 600 rows) must not make random columns hubs."""
    import numpy as np

    from tabular_polygraph._config import HIFConfig
    from tabular_polygraph.fidelity.hif import HIFAuditor

    selected = 0
    for seed in range(5):
        rng = np.random.default_rng(seed)
        real = pd.DataFrame(
            {c: rng.choice(["a", "b", "c"], 600) for c in ("u", "v", "w", "x")}
        )
        selected += len(HIFAuditor(HIFConfig(hubs=4)).fit(real).oracle.hubs)
    assert selected == 0


def test_dependent_columns_still_become_hubs():
    import numpy as np

    from tabular_polygraph.fidelity.hif import HIFAuditor

    rng = np.random.default_rng(0)
    x = rng.choice(["p", "q", "r"], 600)
    noisy_y = np.where(rng.random(600) < 0.8, np.char.upper(x), "Z")
    real = pd.DataFrame({"x": x, "y": noisy_y, "noise": rng.choice(["a", "b"], 600)})
    hubs = HIFAuditor().fit(real).oracle.hubs
    assert {"x", "y"} <= set(hubs) and "noise" not in hubs
