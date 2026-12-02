"""Shared helpers for experiment scripts."""

from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import ks_2samp
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.metrics import accuracy_score, f1_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline

from tabular_polygraph.dataset import load_dataset
from tabular_polygraph.fidelity.hif.orchestrator import hif_score
from tabular_polygraph.fidelity.hif.rules import rule_violation_score
from tabular_polygraph.fidelity.metrics.alpha_beta import AlphaBeta
from tabular_polygraph.fidelity.metrics.correlation import AssociationSimilarity
from tabular_polygraph.fidelity.metrics.ks import KSComplement
from tabular_polygraph.fidelity.metrics.moment_matching import MomentMatching
from tabular_polygraph.fidelity.metrics.tvd import TVComplement
from tabular_polygraph.generators import (
    BaseGenerator,
    CTGANGenerator,
    GaussianCopulaGenerator,
    TabDDPMGenerator,
    TVAEGenerator,
    VineCopulaGenerator,
)

GENERATORS = {
    "gaussian": GaussianCopulaGenerator,
    "gaussian_copula": GaussianCopulaGenerator,
    "copula": GaussianCopulaGenerator,
    "vine": VineCopulaGenerator,
    "ctgan": CTGANGenerator,
    "tvae": TVAEGenerator,
    "tabddpm": TabDDPMGenerator,
}
# Benchmark datasets (all are audited).
BENCHMARK_DATASETS: tuple[str, ...] = (
    "adult",
    "credit",
    "census_acs",
    "online_purchases",
    "supermarket_sales",
)
# Downstream-utility targets.  Only datasets with a genuine prediction target:
# in Online Purchases and Supermarket Sales every learnable target is an
# arithmetic identity of other columns (e.g. item_total = item_subtotal +
# item_tax), so a model trained on real data reaches macro-F1 = 1.0 and the
# non-identity targets are at chance.  Those two datasets are used for the
# identity-verification experiments instead (scripts 09, 17).
UTILITY_TARGETS: dict[str, tuple[str, str]] = {
    "adult": ("income", "classification"),
    "credit": ("default_payment", "classification"),
    "census_acs": ("household_income", "classification"),
}
# Seeds per experiment (42, 43, ...).  Experiments whose downstream-utility
# differences are tested pairwise across seeds use N_SEEDS_PAIRED: the
# benchmark (03, tested by 15), the ablation (06), the threshold sweep (10)
# and the leakage-free scripts (19-22).  With 5 seeds a two-sided Wilcoxon
# signed-rank test cannot go below p = 0.0625.  Descriptive experiments
# (02, 05, 07, 09, 17, 18) use N_SEEDS.
N_SEEDS = 5
N_SEEDS_PAIRED = 10
IDENTITY_DATASETS: tuple[str, ...] = ("online_purchases", "supermarket_sales")
# CTGAN and TVAE take an ``epochs`` budget; TabDDPM's budget is its
# ``steps`` setting (gradient steps).
EPOCH_GENERATORS = {"ctgan", "tvae"}
# Fixed generator settings; part of the synthetic-cache key.
# TabDDPM: 30k gradient steps as in the TabDDPM paper (synthcity's default of
# 1000 epochs is only ~2,000 steps on a 2,000-row table: the noise predictor
# is undertrained and reverse diffusion diverges), batch 1024, and the
# denoising MLP sized as in the original TabDDPM configurations (4 x 1024).
# lr chosen on Credit (2,000 rows, seed 42, 30k steps, Kaggle T4, synthcity
# 0.2.12 implementation) among three candidates; share of continuous values
# at the real min/max (real: 0.0945) / mean KS:
#   synthcity default MLP (3 x 256, lr 2e-3): 0.1435 / 0.0495
#   4 x 1024, lr 1e-3 (chosen):               0.0983 / 0.0419
#   4 x 1024, lr 4.7e-4:                      0.1046 / 0.0431
# (the last is the original TabDDPM's CatBoost-tuned config for UCI credit).
# ``scripts/kaggle_tabddpm.py pull`` reports the same diagnostics per cohort.
GENERATOR_SETTINGS: dict[str, dict] = {
    "tabddpm": {
        "steps": 30_000,
        "batch_size": 1024,
        "lr": 1e-3,
        "weight_decay": 1e-4,
        "num_timesteps": 1000,
        "hidden_layers": 4,
        "hidden_units": 1024,
    },
}

# Candidate TabDDPM configurations (``kaggle_tabddpm.py compare``, script 24): overrides on top of
# GENERATOR_SETTINGS["tabddpm"].  Chosen by convergence diagnostics only,
# never by HIF.  Weight decay 0 and T = 100 follow the original TabDDPM
# implementation's tuned configurations for small datasets.
TABDDPM_CANDIDATES: dict[str, dict] = {
    "settings": {},
    "wd0": {"weight_decay": 0.0},
    "wd0_T100": {"weight_decay": 0.0, "num_timesteps": 100},
    "wd0_lr3e-4": {"weight_decay": 0.0, "lr": 3e-4},
}

# CTGAN/TVAE training budget (the CTGAN/SDV default).  Loss traces are written
# next to the cached samples so convergence can be checked.
DEFAULT_GENERATOR_EPOCHS = 300

# Generated cohorts are cached on disk keyed by (training-data hash,
# generator, seed, epochs, n) so every experiment reuses the same synthetic
# data instead of retraining.  Set TP_SYNTH_CACHE=0 to disable.
SYNTH_CACHE_DIR = Path(
    os.environ.get(
        "TP_SYNTH_CACHE_DIR",
        Path(__file__).resolve().parents[1] / "data" / "synthetic_cache",
    )
)


def _frame_hash(df: pd.DataFrame) -> str:
    h = hashlib.sha256()
    h.update(",".join(map(str, df.columns)).encode())
    h.update(",".join(map(str, df.dtypes)).encode())
    h.update(pd.util.hash_pandas_object(df, index=False).to_numpy().tobytes())
    return h.hexdigest()[:16]


def _cache_enabled() -> bool:
    return os.environ.get("TP_SYNTH_CACHE", "1") != "0"


def load_real(dataset_id: str, n: int = 2000, seed: int = 42) -> pd.DataFrame:
    """Load cached real data, re-casting integer/float dtypes explicitly.

    ``seed`` controls the real-data downsampling draw so per-seed loops include
    real-data sampling variability in their spread.
    """
    real = load_dataset(dataset_id, n=n, random_state=seed)
    for col in real.columns:
        if pd.api.types.is_integer_dtype(real[col]):
            real[col] = real[col].astype("int64")
        elif pd.api.types.is_float_dtype(real[col]):
            real[col] = real[col].astype("float64")
    return real.reset_index(drop=True)


def generator_epochs(
    generator: str, n_train: int, epochs: int | None = None
) -> int | None:
    """Epoch budget of ``generator`` (None for generators without one)."""
    if generator not in EPOCH_GENERATORS:
        return None
    return DEFAULT_GENERATOR_EPOCHS if epochs is None else epochs


def cohort_cache_path(
    real: pd.DataFrame,
    n: int,
    seed: int,
    generator: str,
    epochs: int | None = None,
) -> Path:
    """Cache file of the cohort ``generate(real, n, seed, generator, epochs)``."""
    return _cache_path(
        real, n, seed, generator, generator_epochs(generator, len(real), epochs)
    )


# Bump to invalidate every cached cohort for a reason the recipe below does
# not capture.
CACHE_VERSION = 1
# Libraries that do the generating, per generator (versions enter the key).
_GENERATOR_LIBRARIES: dict[str, tuple[str, ...]] = {
    "gaussian": ("scipy", "numpy"),
    "gaussian_copula": ("scipy", "numpy"),
    "copula": ("scipy", "numpy"),
    "vine": ("pyvinecopulib", "numpy"),
    "ctgan": ("sdv", "ctgan", "torch", "rdt"),
    "tvae": ("sdv", "ctgan", "torch", "rdt"),
    "tabddpm": ("torch", "numpy", "scikit-learn"),
}


def _library_versions(generator: str) -> dict[str, str]:
    """Release versions of the generating libraries.

    A local build tag (e.g. torch ``2.14.1+cu130`` vs ``+cu126``) is dropped:
    CPU and CUDA builds of one release share a cache key, so cohorts made on
    machines with different drivers are recognised as the same recipe.
    """
    from importlib.metadata import PackageNotFoundError, version

    out = {}
    for lib in _GENERATOR_LIBRARIES.get(generator, ()):
        try:
            out[lib] = version(lib).split("+")[0]
        except PackageNotFoundError:
            out[lib] = "missing"
    return out


def _code_fingerprint(generator: str) -> str:
    """Hash of the source that turns training data into a cohort."""
    import inspect

    cls = GENERATORS[generator]
    files = {
        Path(inspect.getsourcefile(cls)),
        Path(inspect.getsourcefile(BaseGenerator)),
    }
    if generator == "tabddpm":
        files.add(Path(inspect.getsourcefile(cls)).with_name("_tabddpm_model.py"))
    h = hashlib.sha256()
    for f in sorted(files):
        h.update(f.name.encode())
        h.update(f.read_bytes())
    return h.hexdigest()[:16]


def cohort_recipe(generator: str, epochs: int | None) -> dict:
    """Everything besides the training data that determines a cohort."""
    return {
        "generator": GENERATORS[generator].__name__,
        "epochs": epochs,
        "settings": dict(sorted(GENERATOR_SETTINGS.get(generator, {}).items())),
        "libraries": _library_versions(generator),
        "code": _code_fingerprint(generator),
        "cache_version": CACHE_VERSION,
    }


def _cache_path(real: pd.DataFrame, n: int, seed: int, generator: str, epochs):
    recipe = cohort_recipe(generator, epochs)
    tag = hashlib.sha256(json.dumps(recipe, sort_keys=True).encode()).hexdigest()[:12]
    return SYNTH_CACHE_DIR / (
        f"{_frame_hash(real)}_{recipe['generator']}_s{seed}_e{epochs or 0}_n{n}"
        f"_{tag}.parquet"
    )


def _read_cached_cohort(path: Path, real: pd.DataFrame, n: int) -> pd.DataFrame:
    syn = pd.read_parquet(path)
    if len(syn) != n or list(syn.columns) != list(real.columns):
        raise RuntimeError(
            f"Cached cohort {path.name} has shape {syn.shape} / columns "
            f"{list(syn.columns)}; expected {n} rows and {list(real.columns)}. "
            "Delete it to regenerate."
        )
    return syn


def write_cohort_metadata(
    cache_path: Path, seed: int, n: int, recipe: dict, **extra
) -> None:
    """Record how a cached cohort was made, next to it (``.json``)."""
    meta = {"seed": seed, "n": n, **recipe, **extra}
    _atomic_write(
        cache_path.with_suffix(".json"),
        lambda p: p.write_text(json.dumps(meta, indent=1, sort_keys=True)),
    )


def generate(
    real: pd.DataFrame,
    n: int,
    seed: int,
    generator: str,
    epochs: int | None = None,
) -> pd.DataFrame:
    """Fit a generator on ``real`` and draw ``n`` synthetic rows (no syn_id).

    Seeds the global RNG *before fitting* so stochastic generators train
    deterministically for a given ``seed`` (TabDDPM is also given ``seed``
    and seeds its own torch RNG).  CTGAN and TVAE train for
    ``DEFAULT_GENERATOR_EPOCHS`` unless ``epochs`` is given; TabDDPM for its
    ``steps`` setting.  Results are cached on disk (see ``SYNTH_CACHE_DIR``)
    together with the training-loss trace.
    """
    from tabular_polygraph._utils import set_seed

    cls = GENERATORS[generator]
    effective_epochs = generator_epochs(generator, len(real), epochs)
    cache_path = _cache_path(real, n, seed, generator, effective_epochs)
    # Seed first so global RNG state after this call is the same on cache hits
    # and misses.
    set_seed(seed)
    if _cache_enabled() and cache_path.exists():
        return _read_cached_cohort(cache_path, real, n)

    kwargs = dict(GENERATOR_SETTINGS.get(generator, {}))
    if effective_epochs is not None:
        kwargs["epochs"] = effective_epochs
    if generator == "tabddpm":
        kwargs["seed"] = seed
    gen = cls(**kwargs)
    gen.fit(real)
    syn = gen.generate(n, seed=seed)
    syn = syn.drop(columns=["syn_id"], errors="ignore").reset_index(drop=True)

    if _cache_enabled():
        _write_cache(cache_path, syn, _loss_trace(gen))
        write_cohort_metadata(
            cache_path,
            seed,
            n,
            cohort_recipe(generator, effective_epochs),
            device="local",
        )
    return syn


def _atomic_write(path: Path, write) -> None:
    """Write via a unique temp file in the same directory, then rename.

    Concurrent writers of the same key each use their own temp file; the last
    rename wins and readers never see a partially written file.
    """
    import tempfile

    fd, tmp_name = tempfile.mkstemp(dir=path.parent, prefix=f".{path.name}.")
    os.close(fd)
    tmp = Path(tmp_name)
    try:
        write(tmp)
        tmp.replace(path)
    finally:
        tmp.unlink(missing_ok=True)


def _write_cache(
    cache_path: Path, syn: pd.DataFrame, losses: pd.DataFrame | None
) -> None:
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    if losses is not None:
        _atomic_write(
            cache_path.with_suffix(".loss.csv"),
            lambda p: losses.to_csv(p, index=False),
        )
    _atomic_write(cache_path, lambda p: syn.to_parquet(p, index=False))


def _loss_trace(gen) -> pd.DataFrame | None:
    """Best-effort extraction of the per-epoch training loss table."""
    for obj in (gen, getattr(gen, "_model", None), getattr(gen, "model", None)):
        if obj is None:
            continue
        for attr in ("loss_values", "_loss_values"):
            val = getattr(obj, attr, None)
            if isinstance(val, pd.DataFrame) and not val.empty:
                return val
        for getter in ("get_loss_values",):
            fn = getattr(obj, getter, None)
            if callable(fn):
                try:
                    val = fn()
                except Exception:  # noqa: BLE001
                    continue
                if isinstance(val, pd.DataFrame) and not val.empty:
                    return val
    return None


def audit_hif(
    real: pd.DataFrame,
    synthetic: pd.DataFrame,
    seed: int = 42,
    **kwargs,
) -> dict:
    """Run the current HIF orchestrator and return its result dict."""
    columns = real.columns.intersection(synthetic.columns).tolist()
    return hif_score(real, synthetic, columns=columns, random_state=seed, **kwargs)


def rule_mask(
    real: pd.DataFrame,
    synthetic: pd.DataFrame,
    min_confidence: float = 0.95,
    min_support: float = 0.005,
    max_rules: int = 25,
    min_lift: float = 1.0,
    max_antecedents: int = 2,
) -> np.ndarray:
    """Return row-level rule-violation mask (1 = violation) for synthetic rows."""
    columns = real.columns.intersection(synthetic.columns).tolist()
    result = rule_violation_score(
        real,
        synthetic,
        columns=columns,
        min_confidence=min_confidence,
        min_support=min_support,
        max_rules=max_rules,
        min_lift=min_lift,
        max_antecedents=max_antecedents,
    )
    return result.get("row_violation_mask", np.zeros(len(synthetic)))


class UtilityEncoding:
    """Downstream feature and label encoding, learned from real training rows.

    Numeric columns are used as they are.  Categorical columns are one-hot
    encoded with the levels seen in the real training rows (a level they never
    show encodes as all zeros), unless they are ID-like (more distinct values
    than ``max_unique_share`` of the rows).  A fixed level cap is unstable:
    Census ``state`` has 51 levels, so a cap of 50 kept or dropped it depending
    on which states a seed's sample contained.

    Labels: a numeric target with more than two values is split at the
    training median; a categorical target is coded by its training
    categories, with -1 for a label the training rows never show.

    The same instance encodes the real training, synthetic and real test
    frames, so all three share one feature space.
    """

    def __init__(
        self,
        train_real: pd.DataFrame,
        synthetic: pd.DataFrame,
        target: str,
        max_unique_share: float = 0.5,
    ) -> None:
        shared = [
            c for c in train_real.columns if c != target and c in synthetic.columns
        ]
        self.target = target
        self.numeric = [
            c for c in shared if pd.api.types.is_numeric_dtype(train_real[c])
        ]
        self.levels = {
            c: sorted(train_real[c].dropna().unique().tolist(), key=str)
            for c in shared
            if c not in self.numeric
            and train_real[c].nunique() <= max_unique_share * len(train_real)
        }
        labels = train_real[target]
        self.median = (
            float(labels.median())
            if pd.api.types.is_numeric_dtype(labels) and labels.nunique() > 2
            else None
        )
        self.classes = (
            None
            if pd.api.types.is_numeric_dtype(labels)
            else labels.astype("category").cat.categories.tolist()
        )

    @property
    def feature_names(self) -> list[str]:
        return self.numeric + [
            f"ohe__{col}_{level}"
            for col, levels in self.levels.items()
            for level in levels
        ]

    def features(self, frame: pd.DataFrame) -> pd.DataFrame:
        columns = {c: frame[c].astype(float) for c in self.numeric}
        for col, levels in self.levels.items():
            for level in levels:
                columns[f"ohe__{col}_{level}"] = (frame[col] == level).astype(float)
        return pd.DataFrame(columns, index=frame.index)[self.feature_names]

    def labels(self, frame: pd.DataFrame) -> pd.Series:
        y = frame[self.target]
        if self.median is not None:
            return (y > self.median).astype(int)
        if self.classes is not None:
            index = {label: i for i, label in enumerate(self.classes)}
            return y.map(index).fillna(-1).astype(int)
        return y.astype(int)


def utility_metrics_on_holdout(
    train_real: pd.DataFrame,
    synthetic: pd.DataFrame,
    test_real: pd.DataFrame,
    target: str,
    seed: int = 42,
) -> dict:
    """Leakage-free TSTR: train a random forest on ``synthetic``, evaluate on
    ``test_real``.

    The caller must ensure that ``test_real`` was split from the real cohort
    before the generator or any filter was fitted.  Feature levels and the
    label encoding come from ``train_real`` only (``UtilityEncoding``).
    Returns macro F1 and accuracy, NaN when the task is undefined (target
    missing, fewer than 10 synthetic rows, no features, one synthetic class).
    """
    undefined = {"f1": np.nan, "accuracy": np.nan}
    frames = (train_real, synthetic, test_real)
    if any(target not in frame.columns for frame in frames) or len(synthetic) < 10:
        return undefined

    encoding = UtilityEncoding(train_real, synthetic, target)
    if not encoding.feature_names:
        return undefined
    y_syn = encoding.labels(synthetic)
    y_test = encoding.labels(test_real)
    known = (y_test >= 0).to_numpy()
    if y_syn.nunique() < 2 or not known.any():
        return undefined

    model = Pipeline(
        [
            ("imputer", SimpleImputer(strategy="median", keep_empty_features=True)),
            ("clf", RandomForestClassifier(n_estimators=100, random_state=seed)),
        ]
    )
    model.fit(encoding.features(synthetic), y_syn)
    predictions = model.predict(encoding.features(test_real)[known])
    y_true = y_test[known]
    return {
        "f1": float(f1_score(y_true, predictions, average="macro", zero_division=0.0)),
        "accuracy": float(accuracy_score(y_true, predictions)),
    }


RANDOM_FILTER_DRAWS = 5


def random_filter_utility(
    train_real: pd.DataFrame,
    synthetic: pd.DataFrame,
    test_real: pd.DataFrame,
    target: str,
    keep: int,
    seed: int,
    draws: int = RANDOM_FILTER_DRAWS,
) -> float:
    """Mean macro-F1 after keeping ``keep`` synthetic rows chosen uniformly at
    random: the control for a filter that keeps the same number of rows."""
    if keep < 10:
        return np.nan
    scores = []
    for draw in range(draws):
        rng = np.random.default_rng([seed, draw])
        kept = synthetic.iloc[
            np.sort(rng.choice(len(synthetic), size=keep, replace=False))
        ]
        scores.append(
            utility_metrics_on_holdout(train_real, kept, test_real, target, seed)["f1"]
        )
    return float(np.nanmean(scores))


def full_cohort(dataset_id: str, n_rows: int, seed: int) -> pd.DataFrame:
    """Real training frame of the full-cohort protocol (scripts 03, 09, 17)."""
    return load_real(dataset_id, n=n_rows, seed=seed).reset_index(drop=True)


def utility_cohort(
    dataset_id: str, target: str, n_rows: int, seed: int, test_size: float = 0.30
) -> tuple[pd.DataFrame, pd.DataFrame, int]:
    """Leakage-free protocol (scripts 19-22): (train, test, synthetic size).

    The synthetic cohort has the size of the full real sample.
    """
    real = full_cohort(dataset_id, n_rows, seed)
    train, test = split_real_for_utility(real, target, seed, test_size)
    return train, test, len(real)


def benchmark_cohort(
    dataset_id: str, n_rows: int, seed: int
) -> tuple[pd.DataFrame, pd.DataFrame | None, int]:
    """Real frames of one benchmark cell (script 03): (train, test, synthetic size).

    Datasets with a utility target use the leakage-free split
    (``utility_cohort``); the others use every sampled row and have no test
    split.  The generator is fitted on ``train``.
    """
    if dataset_id in UTILITY_TARGETS:
        target, _ = UTILITY_TARGETS[dataset_id]
        return utility_cohort(dataset_id, target, n_rows, seed)
    real = full_cohort(dataset_id, n_rows, seed)
    return real, None, len(real)


def label_model_curation(
    X_real: pd.DataFrame,
    y_real: pd.Series,
    X_syn: pd.DataFrame,
    y_syn: pd.Series,
    seed: int,
) -> tuple[np.ndarray, float]:
    """Label-noise baseline: keep synthetic rows whose observed label is
    plausible under a random forest trained on real data.

    The floor is the 5th percentile (min 0.01) of the out-of-bag probability
    of the true class on the real rows.  A synthetic label is looked up among
    the model's classes; a label the real data never shows has probability 0
    and is rejected.  Returns (keep mask, floor).
    """
    model = RandomForestClassifier(
        n_estimators=100, random_state=seed, oob_score=True, n_jobs=-1
    )
    model.fit(X_real, y_real)
    class_index = {label: i for i, label in enumerate(model.classes_)}
    true_idx = np.array([class_index[label] for label in y_real])
    p_true = model.oob_decision_function_[np.arange(len(y_real)), true_idx]
    floor = max(float(np.quantile(p_true, 0.05)), 0.01)

    probabilities = model.predict_proba(X_syn)
    observed = y_syn.map(class_index).fillna(-1).astype(int).to_numpy()
    known = observed >= 0
    p_observed = np.zeros(len(y_syn))
    p_observed[known] = probabilities[np.arange(len(y_syn))[known], observed[known]]
    return p_observed >= floor, floor


def split_real_for_utility(
    real: pd.DataFrame,
    target: str,
    seed: int,
    test_size: float = 0.30,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Split real data before generator or auditor fitting.

    Discrete targets are stratified when class counts permit it. Continuous
    targets are not binned for splitting, so their downstream threshold remains
    a training-only quantity.
    """
    if target not in real.columns:
        raise ValueError(f"Target '{target}' is not present in the real data")
    if not 0.0 < test_size < 1.0:
        raise ValueError("test_size must be strictly between 0 and 1")

    values = real[target]
    stratify = None
    if not (pd.api.types.is_numeric_dtype(values) and values.nunique() > 2):
        counts = values.value_counts(dropna=False)
        n_test = int(np.ceil(len(real) * test_size))
        n_train = len(real) - n_test
        if (
            not counts.empty
            and counts.min() >= 2
            and len(counts) <= n_test
            and len(counts) <= n_train
        ):
            stratify = values

    train, test = train_test_split(
        real, test_size=test_size, random_state=seed, stratify=stratify
    )
    return train.reset_index(drop=True), test.reset_index(drop=True)


def aggregate_metrics(
    real: pd.DataFrame, synthetic: pd.DataFrame, seed: int = 42
) -> dict:
    """Cohort-level fidelity scores, each in [0, 1] (higher is better).

    Keys: association_similarity, moment_matching, ks_complement (numeric
    columns), tv_complement (categorical columns), alpha_precision,
    beta_recall, authenticity.  A score that does not apply (e.g. no
    categorical columns) is NaN; metric errors propagate.
    """
    columns = real.columns.intersection(synthetic.columns).tolist()
    num_cols = [c for c in columns if pd.api.types.is_numeric_dtype(real[c])]
    cat_cols = [c for c in columns if c not in num_cols]
    out: dict = dict.fromkeys(
        ("moment_matching", "ks_complement", "tv_complement"), np.nan
    )
    out["association_similarity"] = AssociationSimilarity().compute(
        real, synthetic, columns
    )["association_similarity"]
    if num_cols:
        out["moment_matching"] = MomentMatching().compute(real, synthetic, num_cols)[
            "mean_score"
        ]
        out["ks_complement"] = KSComplement().compute(real, synthetic, num_cols)[
            "mean_score"
        ]
    if cat_cols:
        out["tv_complement"] = TVComplement().compute(real, synthetic, cat_cols)[
            "mean_score"
        ]
    coverage = AlphaBeta(random_state=seed).compute(real, synthetic, columns)
    for key in ("alpha_precision", "beta_recall", "authenticity"):
        value = coverage.get(key)
        out[key] = np.nan if value is None else value
    return out


def convergence_diagnostics(real: pd.DataFrame, syn: pd.DataFrame) -> dict:
    """Divergence check over continuous columns (> 20 distinct real values).

    An undertrained TabDDPM diverges in reverse diffusion and its values are
    clipped to the column min/max, so the share of synthetic values at the
    real min/max rises well above the real share; mean KS rises with it.
    """
    num = [
        c
        for c in real.columns
        if pd.api.types.is_numeric_dtype(real[c]) and real[c].nunique() > 20
    ]
    if not num:
        return {"share_at_min_or_max": np.nan, "real_share": np.nan, "mean_ks": np.nan}

    def at_bounds(frame: pd.DataFrame) -> float:
        return float(
            np.mean(
                [
                    ((frame[c] >= real[c].max()) | (frame[c] <= real[c].min())).mean()
                    for c in num
                ]
            )
        )

    return {
        "share_at_min_or_max": round(at_bounds(syn), 4),
        "real_share": round(at_bounds(real), 4),
        "mean_ks": round(
            float(np.mean([ks_2samp(real[c], syn[c]).statistic for c in num])), 4
        ),
    }
