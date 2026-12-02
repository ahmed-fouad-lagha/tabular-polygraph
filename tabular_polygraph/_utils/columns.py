from __future__ import annotations

import pandas as pd

DEFAULT_DROP_LIST: set[str] = {
    "syn_id",
    "id",
    "row_id",
    "index",
    "uid",
    "uuid",
    "tract_id",
    "serial_no",
    "fips_code",
    "ip_address",
}


def numeric_columns(df: pd.DataFrame) -> list[str]:
    return [
        c
        for c in df.columns
        if pd.api.types.is_numeric_dtype(df[c])
        and not pd.api.types.is_bool_dtype(df[c])
    ]


def categorical_columns(df: pd.DataFrame) -> list[str]:
    return [
        c
        for c in df.columns
        if not pd.api.types.is_numeric_dtype(df[c]) or pd.api.types.is_bool_dtype(df[c])
    ]


def _code_text(value) -> str:
    """Text form of a code value: integral numbers lose any '.0'."""
    if isinstance(value, str):
        return value
    try:
        as_float = float(value)
    except (TypeError, ValueError):
        return str(value)
    return str(int(as_float)) if as_float.is_integer() else str(value)


def categorical_text(frame: pd.DataFrame) -> pd.DataFrame:
    """Categorical (non-numeric, non-boolean) columns in text form.

    Values such as the integer categories of a ``category`` column become
    their code text (``_code_text``); missing values stay missing.  The real
    frame is put in this form before ``align_to_reference`` aligns the
    synthetic frame to it, so both compare as text.
    """
    out = frame.copy()
    for col in frame.columns:
        s = frame[col]
        if pd.api.types.is_bool_dtype(s) or pd.api.types.is_numeric_dtype(s):
            continue
        out[col] = s.map(lambda v: v if pd.isna(v) else _code_text(v)).astype(object)
    return out


def align_to_reference(real: pd.DataFrame, synthetic: pd.DataFrame) -> pd.DataFrame:
    """Give the synthetic frame the real frame's representation, per column.

    File round trips change representations: category codes such as
    ``"06"`` come back from CSV as the integer 6 (or 6.0), and numeric columns
    can come back as text.  Metrics comparing raw values would then see no
    overlap.  For each shared column:

    * real categorical with all-digit codes: synthetic values become code
      strings, zero-padded only if the real codes have a single fixed width;
    * other real categorical columns: synthetic values become strings;
    * real numeric, synthetic text: parsed as numbers (a warning reports values
      that cannot be parsed).

    Missing values stay missing; other columns are returned unchanged.
    ``real`` is expected with its categorical columns in text form
    (``categorical_text``).
    """
    import warnings

    out = synthetic.copy()
    for col in real.columns.intersection(synthetic.columns):
        r, s = real[col], synthetic[col]
        if pd.api.types.is_bool_dtype(r):
            continue
        if pd.api.types.is_numeric_dtype(r):
            if not pd.api.types.is_numeric_dtype(s):
                parsed = pd.to_numeric(s, errors="coerce")
                bad = int((parsed.isna() & s.notna()).sum())
                if bad:
                    warnings.warn(
                        f"Column '{col}': {bad} synthetic value(s) are not numeric "
                        "and are treated as missing.",
                        UserWarning,
                        stacklevel=2,
                    )
                out[col] = parsed
            continue
        codes = r.dropna().astype(str)
        text = s.map(lambda v: v if pd.isna(v) else _code_text(v))
        if not codes.empty and codes.str.fullmatch(r"\d+").all():
            widths = codes.str.len().unique()
            if len(widths) == 1:
                width = int(widths[0])
                text = text.map(
                    lambda v, w=width: (
                        v if pd.isna(v) or not v.isdigit() else v.zfill(w)
                    )
                )
        out[col] = text.astype(object)
    return out
