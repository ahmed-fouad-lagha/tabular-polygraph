import numpy as np
import pandas as pd

from tabular_polygraph.fidelity.hif import NeighborInvariantContinuity


def test_nic_scorer_manifold_continuity():
    np.random.seed(42)
    n = 200
    groups = np.random.choice(["low", "mid", "high"], n)
    offsets = {"low": -2, "mid": 0, "high": 2}
    noise = np.random.normal(0, 0.3, n)
    vals = np.array([offsets[g] for g in groups]) + noise

    real_cat = pd.DataFrame({"g1": groups, "g2": np.random.choice(["A", "B", "C"], n)})
    real_num = pd.DataFrame({"val": vals})

    syn_cat = pd.DataFrame({"g1": ["low"], "g2": ["A"]})
    syn_num = pd.DataFrame({"val": [offsets["low"] + 0.1]})

    scorer = NeighborInvariantContinuity()
    scorer.fit(real_cat, real_num)
    score, penalties = scorer.score(syn_cat, syn_num)
    assert penalties[0] < 0.5

    syn_cat2 = pd.DataFrame({"g1": ["low"], "g2": ["A"]})
    syn_num2 = pd.DataFrame({"val": [50.0]})
    _, penalties2 = scorer.score(syn_cat2, syn_num2)
    assert penalties2[0] > 0.5


def test_nic_auditor_basic():
    cat_df = pd.DataFrame({"A": ["x", "y"] * 50})
    cont_df = pd.DataFrame({"B": np.random.normal(0, 1, 100)})
    nic = NeighborInvariantContinuity()
    nic.fit(cat_df, cont_df, verbose=False)
    score, penalties = nic.score(cat_df, cont_df)
    assert score >= 0


def test_nic_outlier_detection():
    np.random.seed(42)
    n = 200
    groups = np.random.choice(["low", "high"], n)
    vals = np.where(
        groups == "low", np.random.normal(0, 0.5, n), np.random.normal(5, 0.5, n)
    )

    real_cat = pd.DataFrame({"g": groups})
    real_num = pd.DataFrame({"v": vals})

    scorer = NeighborInvariantContinuity()
    scorer.fit(real_cat, real_num)

    syn_cat = pd.DataFrame({"g": ["low"]})
    syn_num = pd.DataFrame({"v": [0.1]})
    _, p_in = scorer.score(syn_cat, syn_num)

    syn_num_out = pd.DataFrame({"v": [100.0]})
    _, p_out = scorer.score(syn_cat, syn_num_out)

    assert p_out[0] > p_in[0]


def test_numeric_only_table_never_predicts_a_column_from_itself():
    import numpy as np
    import pandas as pd

    from tabular_polygraph.fidelity.hif import HIFAuditor

    rng = np.random.default_rng(0)
    real = pd.DataFrame(rng.normal(size=(800, 3)), columns=["a", "b", "c"])
    nic = HIFAuditor().fit(real).nic_auditor
    assert nic.pca is None  # no categorical context -> no embedding
    for col, reg in nic.regressors.items():
        assert reg.n_features_in_ == 2, col  # exactly the other numeric columns
    # Independent columns: a self-leak would make these near-perfect (R^2 ~ 0.9).
    fresh = pd.DataFrame(rng.normal(size=(800, 3)), columns=["a", "b", "c"])
    ctx = nic._scale_numeric_context(fresh, fit=False)
    for col, reg in nic.regressors.items():
        x = nic._features(np.zeros((len(fresh), 0)), ctx, col)
        y = nic.scalers[col].transform(fresh[[col]].to_numpy()).ravel()
        r2 = 1 - np.mean((y - reg.predict(x)) ** 2) / np.var(y)
        assert r2 < 0.1, (col, r2)


def test_single_numeric_column_is_skipped_not_crashing():
    import numpy as np
    import pandas as pd

    from tabular_polygraph.fidelity.hif import hif_score

    rng = np.random.default_rng(1)
    real = pd.DataFrame({"x": rng.normal(size=300)})
    res = hif_score(real, real)
    assert "nic" not in res["active_layers"]


def test_residual_thresholds_hold_on_fresh_real_rows():
    """Each NIC column's residual threshold (95th percentile) must be exceeded
    by about 5% of fresh genuine rows.  In-sample residual statistics are
    optimistic: on Census ACS they gave ~15% (up to 19% for a column)."""
    import numpy as np
    import pytest

    from tabular_polygraph.dataset import load_dataset
    from tabular_polygraph.dataset.loader import load_cached
    from tabular_polygraph.fidelity.hif import HIFAuditor

    try:
        full = load_cached("census_acs").reset_index(drop=True)
    except (FileNotFoundError, ValueError) as exc:
        pytest.skip(str(exc))
    full = full[list(load_dataset("census_acs", n=10).columns)]
    perm = np.random.default_rng(0).permutation(len(full))
    fit, fresh = full.iloc[perm[:1200]], full.iloc[perm[1200:]]
    auditor = HIFAuditor().fit(fit)
    nic = auditor.nic_auditor
    cat = auditor._categorical_context(auditor._bin(fresh))
    latent = nic.pca.transform(nic.latent_scaler.transform(nic.encoder.transform(cat)))
    ctx = nic._scale_numeric_context(fresh[auditor._numeric_cols], fit=False)
    rates = []
    for col, reg in nic.regressors.items():
        y = nic.scalers[col].transform(fresh[[col]].to_numpy()).ravel()
        resid = np.abs(y - reg.predict(nic._features(latent, ctx, col)))
        rates.append(float((resid > nic.z_thresholds[col]).mean()))
    assert 0.02 <= np.mean(rates) <= 0.08, rates
    assert max(rates) <= 0.10, rates


def test_exactly_determined_column_is_still_audited():
    """A column fully determined by another (here an exact copy) has residual
    threshold ~0; it must still be scored, not silently skipped."""
    import numpy as np
    import pandas as pd

    from tabular_polygraph.fidelity.hif import hif_score

    rng = np.random.default_rng(0)
    g = rng.choice(["a", "b"], 1500)
    x = rng.integers(0, 50, 1500).astype(float)
    real = pd.DataFrame({"g": g, "x": x, "x_copy": x})
    broken = real.iloc[1000:].copy()
    broken["x_copy"] = rng.permutation(broken["x_copy"].to_numpy())
    res = hif_score(real.iloc[:1000], broken, ablation_mode="nic_only")
    assert res["violation_rate"] > 0.8


def test_hif_is_identical_across_blas_thread_counts():
    """Regression: the SVD of NIC differed by ~1e-13 between BLAS thread
    counts, which flipped tree splits and flags (seen on Supermarket Sales)."""
    import sys
    from pathlib import Path

    import numpy as np
    import pytest
    from threadpoolctl import threadpool_limits

    sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "scripts"))
    from _exp_utils import full_cohort, generate
    from tabular_polygraph._config import HIFConfig
    from tabular_polygraph.fidelity.hif import HIFAuditor

    try:
        real = full_cohort("supermarket_sales", 2000, 42)
    except (FileNotFoundError, ValueError) as exc:
        pytest.skip(str(exc))
    synthetic = generate(real, len(real), 42, "gaussian")[real.columns]
    validity = []
    for threads in (1, 4):
        with threadpool_limits(limits=threads, user_api="blas"):
            auditor = HIFAuditor(HIFConfig(random_state=42)).fit(real)
            validity.append(auditor.score(synthetic)["row_validity"])
    np.testing.assert_array_equal(validity[0], validity[1])
