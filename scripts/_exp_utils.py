"""Shared helpers for experiment scripts."""

from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.metrics import accuracy_score, f1_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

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
from tabular_polygraph.generators.tabddpm import TABDDPM_PYTHON_ENV

GENERATORS = {
    "gaussian": GaussianCopulaGenerator,
    "gaussian_copula": GaussianCopulaGenerator,
    "copula": GaussianCopulaGenerator,
    "vine": VineCopulaGenerator,
    "ctgan": CTGANGenerator,
    "tvae": TVAEGenerator,
    "tabddpm": TabDDPMGenerator,
}
# Neural generators take an ``epochs`` budget (for TabDDPM: synthcity n_iter).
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
IDENTITY_DATASETS: tuple[str, ...] = ("online_purchases", "supermarket_sales")
NEURAL_GENERATORS = {"ctgan", "tvae", "tabddpm"}
# Fixed generator settings beyond ``epochs``; part of the synthetic-cache key.
# TabDDPM: synthcity's quantile encoder and batch size, with the denoising MLP
# sized as in the original TabDDPM paper (4 x 1024) and lr 1e-3.  Chosen by the
# Kaggle convergence probe on Credit (scripts/kaggle_tabddpm.py probe).
GENERATOR_SETTINGS: dict[str, dict] = {
    "tabddpm": {
        "batch_size": 1024,
        "encoder": "quantile",
        "lr": 1e-3,
        "hidden_layers": 4,
        "hidden_units": 1024,
    },
}
# TabDDPM budget in gradient steps.  synthcity's ``n_iter`` counts epochs, so
# its default (1000) is only ~2,000 steps on a 2,000-row table: the noise
# predictor is undertrained and reverse diffusion diverges (values explode and
# are clipped to the column min/max).  30k steps, as in the TabDDPM paper,
# converges on Credit (values at min/max 9.8% vs 9.5% real, mean KS 0.042).
TABDDPM_TRAIN_STEPS = 30_000

# The experiments use the repository-local TabDDPM environment unless the
# caller points TP_TABDDPM_PYTHON elsewhere (see scripts/setup_tabddpm_env.sh).
os.environ.setdefault(
    TABDDPM_PYTHON_ENV,
    str(Path(__file__).resolve().parents[1] / ".venv-tabddpm" / "bin" / "python"),
)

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


def tabddpm_epochs(n_train: int, steps: int = TABDDPM_TRAIN_STEPS) -> int:
    """synthcity epochs (``n_iter``) giving at least ``steps`` gradient steps."""
    batch = GENERATOR_SETTINGS["tabddpm"]["batch_size"]
    batches_per_epoch = max(1, -(-n_train // batch))
    return -(-steps // batches_per_epoch)


def generator_epochs(
    generator: str, n_train: int, epochs: int | None = None
) -> int | None:
    """Training budget used for ``generator`` (None for non-neural ones)."""
    if generator not in NEURAL_GENERATORS:
        return None
    if epochs is not None:
        return epochs
    if generator == "tabddpm":
        return tabddpm_epochs(n_train)
    return DEFAULT_GENERATOR_EPOCHS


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
}
_TABDDPM_LOCK = Path(__file__).resolve().parents[1] / "requirements-tabddpm.lock"


def _library_versions(generator: str) -> dict[str, str]:
    from importlib.metadata import PackageNotFoundError, version

    if generator == "tabddpm":  # runs in its own environment: read its lock
        pins = {}
        for line in _TABDDPM_LOCK.read_text().splitlines():
            name, sep, ver = line.partition("==")
            if sep and name in ("synthcity", "torch", "numpy", "pandas"):
                pins[name] = ver.split("+")[0]  # CPU and CUDA builds alike
        return pins
    out = {}
    for lib in _GENERATOR_LIBRARIES.get(generator, ()):
        try:
            out[lib] = version(lib)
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
        files.add(Path(inspect.getsourcefile(cls)).with_name("_tabddpm_runner.py"))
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
    deterministically for a given ``seed``.  Neural generators use
    ``generator_epochs`` (CTGAN/TVAE: ``DEFAULT_GENERATOR_EPOCHS``; TabDDPM:
    ``TABDDPM_TRAIN_STEPS`` gradient steps) unless ``epochs`` is given.  Results are cached
    on disk (see ``SYNTH_CACHE_DIR``) together with the training-loss trace.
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


def _utility_feature_frame(
    real: pd.DataFrame,
    syn: pd.DataFrame,
    target: str,
    max_unique_share: float = 0.5,
) -> tuple[pd.DataFrame, pd.DataFrame, list[str]]:
    """Build a feature set: numeric features + one-hot categorical features.

    Categorical columns are one-hot encoded unless they are ID-like (more
    distinct values than ``max_unique_share`` of the rows).  A fixed level cap
    is unstable: Census ``state`` has 51 levels, so a cap of 50 kept or
    dropped it depending on which states a seed's sample contained.
    """
    num_cols = [c for c in real.columns if pd.api.types.is_numeric_dtype(real[c])]
    cat_cols = [c for c in real.columns if not pd.api.types.is_numeric_dtype(real[c])]

    real_util = real.copy()
    syn_util = syn.copy()
    encoded_cols: list[str] = []

    for col in cat_cols:
        if col == target or col not in syn.columns:
            continue
        if real[col].nunique() > max_unique_share * len(real):
            continue
        dummies = pd.get_dummies(real[col], prefix=f"ohe__{col}").astype(float)
        real_util = pd.concat([real_util, dummies], axis=1)
        syn_dummies = pd.get_dummies(syn[col], prefix=f"ohe__{col}").astype(float)
        for d_col in dummies.columns:
            if d_col in syn_dummies.columns:
                syn_util[d_col] = syn_dummies[d_col]
            else:
                syn_util[d_col] = 0.0
        encoded_cols.extend(dummies.columns)

    feature_cols = [
        c for c in num_cols if c != target and c in syn.columns
    ] + encoded_cols
    return real_util, syn_util, feature_cols


def utility_metrics(
    real: pd.DataFrame,
    syn: pd.DataFrame,
    target: str,
    seed: int = 42,
) -> dict:
    """TSTR: train a Random Forest on synthetic, evaluate on a real holdout.

    Continuous targets are discretized to a binary median split, matching the
    protocol used by the significance/ablation experiments.
    """
    if target not in real.columns or target not in syn.columns:
        return {"f1": np.nan, "accuracy": np.nan, "trr": np.nan}

    real_util, syn_util, feature_cols = _utility_feature_frame(real, syn, target)
    if len(feature_cols) < 1:
        return {"f1": np.nan, "accuracy": np.nan, "trr": np.nan}

    u_real = real_util.copy()
    u_syn = syn_util.copy()
    if pd.api.types.is_numeric_dtype(u_real[target]) and u_real[target].nunique() > 2:
        m = u_real[target].median()
        u_real[target] = (u_real[target] > m).astype(int)
        u_syn[target] = (u_syn[target] > m).astype(int)
    elif not pd.api.types.is_numeric_dtype(u_real[target]):
        cats = u_real[target].astype("category").cat.categories.tolist()
        u_real[target] = u_real[target].map({c: i for i, c in enumerate(cats)})
        u_syn[target] = u_syn[target].map({c: i for i, c in enumerate(cats)}).fillna(-1)

    if u_real[target].nunique() < 2:
        return {"f1": np.nan, "accuracy": np.nan, "trr": np.nan}

    X_real = u_real[feature_cols]
    y_real = u_real[target].astype(int)
    X_syn = u_syn[feature_cols]
    y_syn = u_syn[target].astype(int)

    if len(u_syn) < 10:
        return {"f1": np.nan, "accuracy": np.nan, "trr": np.nan}

    X_tr, X_test, y_tr, y_test = train_test_split(
        X_real, y_real, test_size=0.3, random_state=seed
    )

    pipe = Pipeline(
        [
            (
                "prep",
                ColumnTransformer(
                    [
                        (
                            "num",
                            Pipeline(
                                [
                                    ("imputer", SimpleImputer(strategy="median")),
                                    ("scaler", StandardScaler()),
                                ]
                            ),
                            [
                                c
                                for c in feature_cols
                                if pd.api.types.is_numeric_dtype(u_real[c])
                            ],
                        ),
                        (
                            "cat",
                            Pipeline(
                                [
                                    (
                                        "imputer",
                                        SimpleImputer(strategy="most_frequent"),
                                    ),
                                    (
                                        "ohe",
                                        OneHotEncoder(
                                            handle_unknown="ignore",
                                            sparse_output=False,
                                        ),
                                    ),
                                ]
                            ),
                            [
                                c
                                for c in feature_cols
                                if not pd.api.types.is_numeric_dtype(u_real[c])
                            ],
                        ),
                    ]
                ),
            ),
            ("clf", RandomForestClassifier(n_estimators=100, random_state=seed)),
        ]
    )
    pipe.fit(X_syn, y_syn)
    preds = pipe.predict(X_test)
    f1 = float(f1_score(y_test, preds, average="macro", zero_division=0.0))
    acc = float(accuracy_score(y_test, preds))

    trr_pipe = Pipeline(
        [
            (
                "prep",
                ColumnTransformer(
                    [
                        (
                            "num",
                            Pipeline(
                                [
                                    ("imputer", SimpleImputer(strategy="median")),
                                    ("scaler", StandardScaler()),
                                ]
                            ),
                            [
                                c
                                for c in feature_cols
                                if pd.api.types.is_numeric_dtype(u_real[c])
                            ],
                        ),
                        (
                            "cat",
                            Pipeline(
                                [
                                    (
                                        "imputer",
                                        SimpleImputer(strategy="most_frequent"),
                                    ),
                                    (
                                        "ohe",
                                        OneHotEncoder(
                                            handle_unknown="ignore",
                                            sparse_output=False,
                                        ),
                                    ),
                                ]
                            ),
                            [
                                c
                                for c in feature_cols
                                if not pd.api.types.is_numeric_dtype(u_real[c])
                            ],
                        ),
                    ]
                ),
            ),
            ("clf", RandomForestClassifier(n_estimators=100, random_state=seed)),
        ]
    )
    trr_pipe.fit(X_tr, y_tr)
    trr = float(
        f1_score(y_test, trr_pipe.predict(X_test), average="macro", zero_division=0.0)
    )

    return {"f1": f1, "accuracy": acc, "trr": trr}


def utility_metrics_on_holdout(
    train_real: pd.DataFrame,
    synthetic: pd.DataFrame,
    test_real: pd.DataFrame,
    target: str,
    seed: int = 42,
) -> dict:
    """Leakage-free TSTR evaluation on a real test set held out in advance.

    The caller must ensure that ``test_real`` was split from the real cohort
    before fitting the generator or HIF.  Feature categories and target
    transformations are learned from ``train_real`` only.
    """
    frames = (train_real, synthetic, test_real)
    if any(target not in frame.columns for frame in frames) or len(synthetic) < 10:
        return {"f1": np.nan, "accuracy": np.nan}

    train_util, syn_util, feature_cols = _utility_feature_frame(
        train_real, synthetic, target
    )
    if not feature_cols:
        return {"f1": np.nan, "accuracy": np.nan}

    test_util = test_real.copy()
    categorical_features = [
        col
        for col in train_real.columns
        if not pd.api.types.is_numeric_dtype(train_real[col])
        and col != target
        and col in synthetic.columns
        and train_real[col].nunique() <= 50
    ]
    for col in categorical_features:
        train_dummies = pd.get_dummies(train_real[col], prefix=f"ohe__{col}").astype(
            float
        )
        test_dummies = pd.get_dummies(test_real[col], prefix=f"ohe__{col}").astype(
            float
        )
        for dummy_col in train_dummies.columns:
            test_util[dummy_col] = test_dummies.get(dummy_col, 0.0)

    def encode_target(frame: pd.DataFrame) -> pd.Series:
        if (
            pd.api.types.is_numeric_dtype(train_real[target])
            and train_real[target].nunique() > 2
        ):
            return (frame[target] > train_real[target].median()).astype(int)
        if not pd.api.types.is_numeric_dtype(train_real[target]):
            categories = train_real[target].astype("category").cat.categories
            category_map = {
                category: index for index, category in enumerate(categories)
            }
            return frame[target].map(category_map).fillna(-1).astype(int)
        return frame[target].astype(int)

    y_syn = encode_target(syn_util)
    y_test = encode_target(test_util)
    valid_test = y_test >= 0
    if y_syn.nunique() < 2 or not valid_test.any():
        return {"f1": np.nan, "accuracy": np.nan}

    numeric_features = [
        col for col in feature_cols if pd.api.types.is_numeric_dtype(train_util[col])
    ]
    categorical_model_features = [
        col for col in feature_cols if col not in numeric_features
    ]
    preprocessor = ColumnTransformer(
        [
            (
                "num",
                Pipeline(
                    [
                        ("imputer", SimpleImputer(strategy="median")),
                        ("scaler", StandardScaler()),
                    ]
                ),
                numeric_features,
            ),
            (
                "cat",
                Pipeline(
                    [
                        ("imputer", SimpleImputer(strategy="most_frequent")),
                        (
                            "ohe",
                            OneHotEncoder(handle_unknown="ignore", sparse_output=False),
                        ),
                    ]
                ),
                categorical_model_features,
            ),
        ]
    )
    model = Pipeline(
        [
            ("prep", preprocessor),
            ("clf", RandomForestClassifier(n_estimators=100, random_state=seed)),
        ]
    )
    model.fit(syn_util[feature_cols], y_syn)
    predictions = model.predict(test_util.loc[valid_test, feature_cols])
    return {
        "f1": float(
            f1_score(
                y_test.loc[valid_test], predictions, average="macro", zero_division=0.0
            )
        ),
        "accuracy": float(accuracy_score(y_test.loc[valid_test], predictions)),
    }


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
