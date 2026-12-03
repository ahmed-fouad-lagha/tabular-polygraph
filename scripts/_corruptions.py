"""Corruptions planted into synthetic cohorts (scripts 02 and 05).

Every function has the signature ``fn(syn, reference, level, rng)`` and returns
``(corrupted, changed)``: a copy of ``syn`` in which ``round(level * len(syn))``
rows were selected for change, and a boolean frame (rows x columns) of the
cells whose value actually differs from ``syn``.  A row counts as corrupted
when any of its cells changed (``changed.any(axis=1)``): a selected row that
happened to draw its own values back is not.  ``changed`` also tells which
columns a corruption touched, for evaluating attribution.  ``level = 0``
changes nothing.  ``reference`` is the real data the values are drawn from.

Error types (marked rows are wrong; detection is scored with F1/AUC):

* ``marginal_resampling``: the whole row is replaced by values drawn
  independently from each real column, so every value is plausible on its
  own but the joint structure is gone.
* ``conditional_swap``: in the most correlated numeric pair (c1, c2), c2 is
  replaced by a real value from the opposite half of c1, keeping the
  marginals but breaking the dependency.
* ``imputation_artifact``: half the columns of the row are set to the real
  median (numeric; rounded for integer columns) or mode (categorical), as a
  naive imputer would.

Negative controls (marked rows are *valid*; an auditor should flag them no
more often than genuine rows, so the flag rate is reported, not F1):

* ``near_duplicate``: the row is replaced by a near-copy (1% noise on numeric
  columns) of another synthetic row.
* ``real_shifted``: the row is replaced by a genuine real row, drawn without
  replacement from the upper quartile of one numeric column of ``reference``;
  pass real rows the auditor never saw (a holdout) so these are verified-valid
  records from a shifted subpopulation.  Because rows are drawn without
  replacement, at most that quartile's size are replaced, which can be fewer
  than ``round(level * len(syn))`` when ``reference`` is small.
"""

from __future__ import annotations

from collections.abc import Callable

import numpy as np
import pandas as pd

Corruption = Callable[
    [pd.DataFrame, pd.DataFrame, float, np.random.Generator],
    tuple[pd.DataFrame, pd.DataFrame],
]


def _pick_rows(
    n_rows: int, level: float, rng: np.random.Generator, cap: int | None = None
) -> np.ndarray:
    n = int(round(n_rows * level))
    if cap is not None:
        n = min(n, cap)
    return rng.choice(n_rows, size=n, replace=False) if n > 0 else np.empty(0, int)


def changed_cells(original: pd.DataFrame, corrupted: pd.DataFrame) -> pd.DataFrame:
    """Cells whose value differs (missing equals missing)."""
    same = (original == corrupted) | (original.isna() & corrupted.isna())
    return ~same


def _numeric(df: pd.DataFrame) -> list[str]:
    return [
        c
        for c in df.columns
        if pd.api.types.is_numeric_dtype(df[c])
        and not pd.api.types.is_bool_dtype(df[c])
    ]


def marginal_resampling(syn, reference, level, rng):
    out = syn.copy()
    rows = _pick_rows(len(out), level, rng)
    for col in out.columns:
        pool = reference[col].dropna().to_numpy()
        if len(rows) and len(pool):
            out.iloc[rows, out.columns.get_loc(col)] = rng.choice(pool, size=len(rows))
    return out, changed_cells(syn, out)


def conditional_swap(syn, reference, level, rng):
    out = syn.copy()
    rows = _pick_rows(len(out), level, rng)
    num_cols = _numeric(out)
    if len(num_cols) < 2 or not len(rows):
        return out, changed_cells(syn, out)
    corr = reference[num_cols].corr().abs()
    np.fill_diagonal(corr.values, 0)
    c1, c2 = (str(c) for c in corr.stack().idxmax())
    median_c1 = float(reference[c1].median())
    low = reference.loc[reference[c1] < median_c1, c2].dropna().to_numpy()
    high = reference.loc[reference[c1] >= median_c1, c2].dropna().to_numpy()
    fallback = reference[c2].dropna().to_numpy()
    is_int = pd.api.types.is_integer_dtype(out[c2])
    for idx in rows:
        row_id = out.index[idx]
        pool = low if float(out.at[row_id, c1]) >= median_c1 else high
        value = rng.choice(pool if len(pool) else fallback)
        out.at[row_id, c2] = int(np.round(float(value))) if is_int else value
    return out, changed_cells(syn, out)


def _fill_value(col: pd.Series):
    """Median for numeric columns (rounded for integer columns, as an imputer
    filling an integer column would), mode otherwise."""
    if pd.api.types.is_numeric_dtype(col) and not pd.api.types.is_bool_dtype(col):
        median = col.median()
        return int(round(median)) if pd.api.types.is_integer_dtype(col) else median
    return col.mode().iloc[0]


def imputation_artifact(syn, reference, level, rng):
    out = syn.copy()
    rows = _pick_rows(len(out), level, rng)
    columns = out.columns.tolist()
    fill = {c: _fill_value(reference[c]) for c in columns if reference[c].notna().any()}
    for idx in rows:
        for col in rng.choice(columns, size=max(1, len(columns) // 2), replace=False):
            if col in fill:
                out.iloc[idx, out.columns.get_loc(col)] = fill[col]
    return out, changed_cells(syn, out)


def near_duplicate(syn, reference, level, rng):
    out = syn.copy()
    rows = _pick_rows(len(out), level, rng)
    sources = rng.choice(len(syn), size=len(rows), replace=True)
    copies = syn.iloc[sources].copy().reset_index(drop=True)
    for col in _numeric(copies):
        std = float(syn[col].std())
        if std > 0 and len(rows):
            noise = rng.normal(0, 0.01 * std, size=len(rows))
            if pd.api.types.is_integer_dtype(copies[col]):
                copies[col] = (copies[col] + np.round(noise)).astype(copies[col].dtype)
            else:
                copies[col] = copies[col] + noise
    for i, idx in enumerate(rows):
        out.iloc[idx] = copies.iloc[i]
    return out, changed_cells(syn, out)


def real_shifted(syn, reference, level, rng):
    out = syn.copy()
    num_cols = _numeric(reference)
    pool = reference
    if num_cols:
        col = num_cols[0]
        pool = reference[reference[col] >= reference[col].quantile(0.75)]
    rows = _pick_rows(len(out), level, rng, cap=len(pool))
    picked = pool.iloc[rng.choice(len(pool), size=len(rows), replace=False)]
    for i, idx in enumerate(rows):
        out.iloc[idx] = picked.iloc[i][out.columns]
    return out, changed_cells(syn, out)


ERROR_TYPES: dict[str, Corruption] = {
    "marginal_resampling": marginal_resampling,
    "conditional_swap": conditional_swap,
    "imputation_artifact": imputation_artifact,
}
CONTROL_TYPES: dict[str, Corruption] = {
    "near_duplicate": near_duplicate,
    "real_shifted": real_shifted,
}
