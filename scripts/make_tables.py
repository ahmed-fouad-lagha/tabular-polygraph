"""
LaTeX tables of the results, generated from the experiment outputs.

Every table is computed from the per-seed (``_raw``) files with one summary
function (``seed_summary``: mean over seeds, standard error, 95% t-interval),
so all tables report the same statistics computed the same way; differences
between two filters are paired per seed.  Where a script's own summary file
already has that layout it is read directly.

Each table is written as a ``tabular`` (booktabs) to ``<dest>/<name>.tex``;
captions and labels belong to the document that ``\\input``s these files.
A table whose inputs are missing is skipped with a message, so a partial run
produces the tables it can.  Nothing is marked "best": with overlapping
intervals that would mislead.

Cells: ``mean ± SEM`` for a per-seed quantity, ``+d [lo, hi]`` for a paired
difference with its 95% interval, ``--`` when undefined.

Run (after the experiments; ``scripts/run_all.sh`` does so as its last step):
    python scripts/make_tables.py            # outputs/ -> outputs/tables/
"""

from __future__ import annotations

import argparse
import sys
from collections.abc import Callable
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))

# ruff: noqa: E402
from _exp_utils import seed_summary

DECIMALS = 3
TOP_LEVEL = 0.4  # corruption level of the main detection tables

DATASETS = {
    "census_acs": "Census ACS",
    "adult": "Adult",
    "credit": "Credit",
    "online_purchases": "Online Purchases",
    "supermarket_sales": "Supermarket Sales",
}
GENERATORS = {
    "gaussian": "Gaussian copula",
    "gaussian_copula": "Gaussian copula",
    "vine": "Vine copula",
    "ctgan": "CTGAN",
    "tvae": "TVAE",
    "tabddpm": "TabDDPM",
    "sdv_gaussian_copula": "SDV Gaussian copula",
}
METHODS = {
    "HIF": "HIF",
    "FRaC": "FRaC",
    "ALSO": "ALSO",
    "Data-SUITE (uncertainty)": "Data-SUITE (unc.)",
    "Data-SUITE (inconsistency)": "Data-SUITE (inc.)",
    "Long et al. rules": "Rule checks",
    "GMM": "Gaussian mixture",
    "IsolationForest": "Isolation Forest",
    "LOF": "LOF",
}
CORRUPTIONS = {
    "marginal_resampling": "Marginal resampling",
    "conditional_swap": "Conditional swap",
    "imputation_artifact": "Imputation artefact",
    "near_duplicate": "Near duplicate",
    "real_shifted": "Shifted genuine",
}
VARIANTS = [
    "Full (geometric)",
    "LSE",
    "NIC",
    "Rules",
    "LSE+NIC",
    "LSE+Rules",
    "NIC+Rules",
    "Full (arithmetic)",
    "Full (harmonic)",
    "Full (product)",
    "Full (min)",
    "Full (vote)",
]
AGGREGATORS = ["geometric", "arithmetic", "harmonic", "product", "min", "vote"]


# --------------------------------------------------------------------------
# cell formatting


def _finite(*values) -> bool:
    return all(v is not None and np.isfinite(v) for v in values)


def num(value: float, digits: int = DECIMALS, sign: bool = False) -> str:
    """``value`` rounded, with a typeset minus sign.

    Unsigned values never show a negative zero. Signed values (differences
    and their interval bounds) keep the sign of the unrounded value, so an
    interval such as [-0.0078, -0.0002] reads ``[-0.008, -0.000]`` and is
    not mistaken for one that contains zero.
    """
    negative = float(value) < 0
    value = round(float(value), digits) + 0.0  # -0.0 + 0.0 == 0.0
    text = f"{abs(value) if sign else value:.{digits}f}"
    if sign:
        return ("$-$" if negative else "+") + text
    return "$-$" + text[1:] if text.startswith("-") else text


def fmt(mean, sem=np.nan, digits: int = DECIMALS) -> str:
    """``mean ± sem`` (``mean`` alone when the spread is undefined)."""
    if not _finite(mean):
        return "--"
    if not _finite(sem):
        return num(mean, digits)
    return f"{num(mean, digits)} $\\pm$ {num(sem, digits)}"


def fmt_delta(mean, low, high, digits: int = DECIMALS) -> str:
    """A paired difference with its 95% interval: ``+d [lo, hi]``."""
    if not _finite(mean):
        return "--"
    if not _finite(low, high):
        return num(mean, digits, sign=True)
    return f"{num(mean, digits, sign=True)} [{num(low, digits, sign=True)}, {num(high, digits, sign=True)}]"


def cell(row: pd.Series, metric: str, digits: int = DECIMALS, scale: float = 1.0):
    """``mean ± sem`` of ``metric`` from a ``seed_summary`` row."""
    return fmt(
        row.get(f"{metric}_mean", np.nan) * scale,
        row.get(f"{metric}_sem", np.nan) * scale,
        digits,
    )


def delta_cell(row: pd.Series, metric: str, digits: int = DECIMALS) -> str:
    return fmt_delta(
        row.get(f"{metric}_mean", np.nan),
        row.get(f"{metric}_ci_low", np.nan),
        row.get(f"{metric}_ci_high", np.nan),
        digits,
    )


def label(mapping: dict[str, str], key) -> str:
    return mapping.get(key, str(key).replace("_", r"\_"))


def ordered(frame: pd.DataFrame, column: str, order) -> pd.DataFrame:
    """Rows sorted by ``order`` of ``column`` (unknown values last, as found)."""
    rank = {v: i for i, v in enumerate(order)}
    key = frame[column].map(lambda v: rank.get(v, len(rank)))
    return (
        frame.assign(_rank=key)
        .sort_values("_rank", kind="stable")
        .drop(columns="_rank")
    )


# --------------------------------------------------------------------------
# tabular


def stack(*lines: str) -> str:
    """A header cell on several lines."""
    if len(lines) == 1:
        return lines[0]
    return "\\begin{tabular}[b]{@{}c@{}}" + r" \\ ".join(lines) + "\\end{tabular}"


def tabular(
    header: list[str],
    rows: list[list[str] | str],
    align: str | None = None,
    group_breaks: list[int] | None = None,
    spans: list[tuple[str, int]] | None = None,
) -> str:
    """A booktabs ``tabular``; a ``\\midrule`` precedes each row index in
    ``group_breaks``; a row given as a string (``group_header``) is
    written as is.  ``spans`` adds a header line above ``header`` of
    ``(text, number of columns)`` covering every column, each non-empty text
    ruled underneath.  The outer column padding is removed (``@{}``) so the
    table aligns with the text block."""
    align = "@{}" + (align or "l" * len(header)) + "@{}"
    breaks = set(group_breaks or [])
    lines = [f"\\begin{{tabular}}{{{align}}}", "\\toprule"]
    if spans:
        if sum(n for _, n in spans) != len(header):
            raise ValueError("spans must cover the header")
        cells, rules, start = [], [], 1
        for text, n in spans:
            if not text:
                cells.append(" & ".join([""] * n))  # n empty cells
            elif n == 1:
                cells.append(text)
            else:
                cells.append(f"\\multicolumn{{{n}}}{{c}}{{{text}}}")
            if text:
                rules.append(f"\\cmidrule(lr){{{start}-{start + n - 1}}}")
            start += n
        lines += [" & ".join(cells) + r" \\", "".join(rules)]
    lines.append(" & ".join(header) + r" \\")
    lines.append("\\midrule")
    for i, row in enumerate(rows):
        if i in breaks and i > 0:
            lines.append("\\midrule")
        lines.append(row if isinstance(row, str) else " & ".join(row) + r" \\")
    lines += ["\\bottomrule", "\\end{tabular}", ""]
    return "\n".join(lines)


def group_header(text: str, ncols: int) -> str:
    """A row spanning the table that heads a block of rows."""
    return f"\\multicolumn{{{ncols}}}{{@{{}}l}}{{{text}}} \\\\"


def grouped_rows(
    frame: pd.DataFrame, group: str, make_row: Callable[[pd.Series, bool], list[str]]
) -> tuple[list[list[str]], list[int]]:
    """Rows of ``frame`` with the group's label on its first row only."""
    rows, breaks, previous = [], [], object()
    for _, r in frame.iterrows():
        first = r[group] != previous
        if first:
            breaks.append(len(rows))
            previous = r[group]
        rows.append(make_row(r, first))
    return rows, breaks


def read(path: Path) -> pd.DataFrame | None:
    return pd.read_csv(path) if path.exists() else None


def paired(
    raw: pd.DataFrame, keys: list[str], a: str, b: str, name: str
) -> pd.DataFrame:
    """Per-group paired difference ``a - b`` over seeds."""
    frame = raw.assign(**{name: raw[a] - raw[b]})
    return seed_summary(frame, keys, [name], decimals=6)


# --------------------------------------------------------------------------
# tables


def table_architecture(out: Path) -> str | None:
    """Cross-architecture audit (script 03) with the real-data reference (14)."""
    raw = read(out / "full_benchmark.csv")
    if raw is None:
        return None
    metrics = [
        "ks_complement",
        "association_similarity",
        "alpha_precision",
        "beta_recall",
        "hif_score",
    ]
    s = seed_summary(raw, ["dataset", "generator"], metrics, decimals=6)
    real = read(out / "real_data_reference_raw.csv")
    if real is not None:
        # held-out real records give the pass rate expected of genuine data;
        # the training records HIF was fitted on show what replaying them gives
        splits = {"held_out": "real", "replay_train": "real_train"}
        refs = real[real["split"].isin(splits)].assign(
            generator=lambda f: f["split"].map(splits)
        )
        s = pd.concat(
            [
                s,
                seed_summary(refs, ["dataset", "generator"], ["hif_score"], decimals=6),
            ],
            ignore_index=True,
        )
    real_rows = {"real": "Real (held out)", "real_train": "Real (training)"}
    s = ordered(ordered(s, "generator", [*GENERATORS, *real_rows]), "dataset", DATASETS)

    def row(r, first):
        name = real_rows.get(r["generator"]) or label(GENERATORS, r["generator"])
        return [
            label(DATASETS, r["dataset"]) if first else "",
            name,
            *(cell(r, m) for m in metrics),
        ]

    rows, breaks = grouped_rows(s, "dataset", row)
    header = [
        "Dataset",
        "Generator",
        "KS",
        stack("Assoc.", "similarity"),
        r"$\alpha$-precision",
        r"$\beta$-recall",
        stack("HIF", "pass rate"),
    ]
    return tabular(header, rows, "llccccc", breaks)


def table_layers(out: Path) -> str | None:
    """Share of synthetic rows each HIF layer rejects at the target rate (03)."""
    raw = read(out / "full_benchmark.csv")
    if raw is None:
        return None
    metrics = [
        "lse_violation_rate",
        "nic_violation_rate",
        "rule_violation_rate",
        "violation_rate",
    ]
    s = seed_summary(raw, ["dataset", "generator"], metrics, decimals=6)
    s = ordered(ordered(s, "generator", GENERATORS), "dataset", DATASETS)

    def row(r, first):
        return [
            label(DATASETS, r["dataset"]) if first else "",
            label(GENERATORS, r["generator"]),
            *(cell(r, m) for m in metrics),
        ]

    rows, breaks = grouped_rows(s, "dataset", row)
    return tabular(
        ["Dataset", "Generator", "LSE", "NIC", "Rules", "Flagged (HIF)"],
        rows,
        "llcccc",
        breaks,
    )


MIN_SATISFYING = 10  # as script 26: a rate or ROC-AUC needs ten rows per class


def few_satisfying_left_out(raw: pd.DataFrame) -> pd.DataFrame:
    """Blank the flag rate on satisfying rows and the ROC-AUC of seeds with
    fewer than ``MIN_SATISFYING`` identity-satisfying rows (script 09)."""
    n_satisfying = (raw["n_rows"] * (1 - raw["violation_rate"])).round()
    few = n_satisfying < MIN_SATISFYING
    return raw.assign(
        flag_rate_satisfying=raw["flag_rate_satisfying"].mask(few),
        roc_auc=raw["roc_auc"].mask(few),
    )


def table_identity(
    out: Path, methods: list[str] | None = None, datasets: list[str] | None = None
) -> str | None:
    """Identity-violating synthetic rows each method flags (script 09); one
    block per dataset and generator, headed by the share of violating rows.
    Spearman: correlation of the score with the size of the violation.  The
    flag rate on satisfying rows and the ROC-AUC use only seeds with at least
    ten satisfying rows."""
    raw = read(out / "identity_verification_raw.csv")
    if raw is None:
        return None
    if methods is not None:
        raw = raw[raw["method"].isin(methods)]
    if datasets is not None:
        raw = raw[raw["dataset"].isin(datasets)]
    if raw.empty:
        return None
    raw = few_satisfying_left_out(raw)
    metrics = [
        "violation_rate",
        "recall_violating",
        "flag_rate_satisfying",
        "precision",
        "roc_auc",
        "spearman_severity",
    ]
    s = seed_summary(raw, ["dataset", "generator", "method"], metrics, decimals=6)
    s = ordered(
        ordered(ordered(s, "method", METHODS), "generator", GENERATORS),
        "dataset",
        DATASETS,
    )
    header = [
        "Method",
        "Recall",
        stack("Flags", "(satisfying)"),
        "Precision",
        "ROC-AUC",
        stack("Spearman", "(size)"),
    ]
    rows, breaks = [], []
    for (dataset, generator), g in s.groupby(["dataset", "generator"], sort=False):
        breaks.append(len(rows))
        title = f"{label(DATASETS, dataset)}, {label(GENERATORS, generator)}"
        rows.append(
            group_header(
                f"\\emph{{{title}}}: violating records {cell(g.iloc[0], 'violation_rate')}",
                len(header),
            )
        )
        rows += [
            [label(METHODS, r["method"]), *(cell(r, m) for m in metrics[1:])]
            for _, r in g.iterrows()
        ]
    return tabular(header, rows, "lccccc", breaks)


def table_identity_hif(out: Path) -> str | None:
    """HIF on the identity-violating synthetic records (script 09), one row per
    generator and one column group per dataset: the share of records that
    violate an identity, the share of those HIF flags, and the correlation of
    HIF's score with the size of the violation.  The rule checks, which are
    given the identities, flag every violating record; every method and
    every metric is in ``identity_all_<dataset>``."""
    raw = read(out / "identity_verification_raw.csv")
    if raw is None:
        return None
    raw = raw[raw["method"] == "HIF"]
    if raw.empty:
        return None
    metrics = ["violation_rate", "recall_violating", "spearman_severity"]
    s = seed_summary(raw, ["dataset", "generator"], metrics, decimals=6)
    datasets = [d for d in DATASETS if d in set(s["dataset"])]
    generators = [g for g in GENERATORS if g in set(s["generator"])]
    rows = []
    for generator in generators:
        row = [label(GENERATORS, generator)]
        for dataset in datasets:
            hit = s[(s["dataset"] == dataset) & (s["generator"] == generator)]
            row += [cell(hit.iloc[0], m) if len(hit) else "--" for m in metrics]
        rows.append(row)
    header = ["Generator"] + [
        "Violating",
        "HIF recall",
        stack("Spearman", "(size)"),
    ] * len(datasets)
    spans = [("", 1)] + [(label(DATASETS, d), len(metrics)) for d in datasets]
    return tabular(header, rows, "l" + "c" * len(metrics) * len(datasets), None, spans)


def table_identity_layers(out: Path) -> str | None:
    """Which HIF layer catches the identity-violating rows (script 09): the
    share of caught violating rows attributed to each layer.  Script 09 stores
    counts and omits a layer that caught nothing, so a missing count is 0."""
    raw = read(out / "identity_verification_raw.csv")
    if raw is None:
        return None
    hif = raw[raw["method"] == "HIF"].copy()
    counts = [f"hif_caught_{k}" for k in ("lse", "nic", "rules")]
    for c in counts:
        hif[c] = hif[c].fillna(0) if c in hif else 0.0
    total = hif[counts].sum(axis=1)
    metrics = []
    for c in counts:
        hif[c + "_share"] = (hif[c] / total).where(total > 0)
        metrics.append(c + "_share")
    s = seed_summary(hif, ["dataset", "generator"], metrics, decimals=6)
    s = ordered(ordered(s, "generator", GENERATORS), "dataset", DATASETS)

    def row(r, first):
        return [
            label(DATASETS, r["dataset"]) if first else "",
            label(GENERATORS, r["generator"]),
            *(cell(r, m) for m in metrics),
        ]

    rows, breaks = grouped_rows(s, "dataset", row)
    return tabular(
        ["Dataset", "Generator", "LSE", "NIC", "Rules"], rows, "llccc", breaks
    )


def applicable_detectors(frame: pd.DataFrame, dataset: str) -> pd.DataFrame:
    """Census ACS has no exact constraints for the rule-check baseline."""
    if dataset == "census_acs":
        return frame[frame["method"] != "Long et al. rules"]
    return frame


def _detection(out: Path, dataset: str) -> pd.DataFrame | None:
    raw = read(out / f"detection_{dataset}_raw.csv")
    return applicable_detectors(raw, dataset) if raw is not None else None


def pct(level: float) -> str:
    return f"{round(level * 100)}\\%"


def _method_grid(
    s: pd.DataFrame,
    columns: list[tuple[str, dict, str]],
    extra_row: Callable[[pd.DataFrame], list[str]] | None = None,
    spans: list[tuple[str, int]] | None = None,
    group_heading: str = "Error type",
) -> str:
    """Rows grouped by error type, one per method; each column is
    ``(header, {key: value, ...}, metric)`` selecting one summary row."""
    rows, breaks = [], []
    for c in [c for c in CORRUPTIONS if c in set(s["corruption"])]:
        part = s[s["corruption"] == c]
        breaks.append(len(rows))
        for i, method in enumerate(m for m in METHODS if m in set(part["method"])):
            sub = part[part["method"] == method]
            row = [label(CORRUPTIONS, c) if i == 0 else "", label(METHODS, method)]
            for _, where, metric in columns:
                hit = sub
                for key, value in where.items():
                    hit = hit[hit[key] == value]
                row.append(cell(hit.iloc[0], metric) if len(hit) else "--")
            rows.append(row)
        if extra_row is not None:
            rows.append(extra_row(part))
    header = [group_heading, "Method", *(h for h, _, _ in columns)]
    spans = [("", 1), ("", 1), *spans] if spans else None
    return tabular(header, rows, "ll" + "c" * len(columns), breaks, spans)


def table_detection(out: Path, dataset: str) -> str | None:
    """ROC-AUC and recall at the cut-off per error type, method and corruption
    level (script 05), genuine cohort.  Each method's measured false-rejection
    rate is in ``genuine_flags``."""
    raw = _detection(out, dataset)
    if raw is None:
        return None
    raw = raw[(raw["cohort"] == "real") & (raw["kind"] == "error")]
    s = seed_summary(
        raw, ["corruption", "level", "method"], ["roc_auc", "recall"], decimals=6
    )
    levels = sorted(s["level"].unique())
    metrics = (("roc_auc", "ROC-AUC"), ("recall", "Recall at the cut-off"))
    columns = [
        (pct(lv), {"level": lv}, metric) for metric, _ in metrics for lv in levels
    ]
    return _method_grid(s, columns, spans=[(name, len(levels)) for _, name in metrics])


def table_detection_levels(out: Path, dataset: str, metric: str = "f1") -> str | None:
    """One metric per error type, method, cohort and level (script 05)."""
    raw = _detection(out, dataset)
    if raw is None:
        return None
    raw = raw[raw["kind"] == "error"]
    s = seed_summary(
        raw, ["cohort", "corruption", "level", "method"], [metric], decimals=6
    )
    levels = sorted(s["level"].unique())
    cohorts = [
        (c, n)
        for c, n in (("real", "Genuine"), ("synthetic", "Synthetic"))
        if c in set(s["cohort"])
    ]
    columns = [
        (pct(lv), {"cohort": cohort, "level": lv}, metric)
        for cohort, _ in cohorts
        for lv in levels
    ]
    return _method_grid(
        s, columns, spans=[(f"{name} cohort", len(levels)) for _, name in cohorts]
    )


def table_controls(out: Path, dataset: str) -> str | None:
    """Negative controls: flag rate of valid but unusual rows (script 05)."""
    raw = _detection(out, dataset)
    if raw is None:
        return None
    raw = raw[raw["kind"] == "control"]
    s = seed_summary(
        raw,
        ["corruption", "level", "method"],
        ["flag_rate_marked", "flag_rate_unmarked"],
        decimals=6,
    )
    levels = sorted(s["level"].unique())
    columns = [
        (heading, {"level": level}, metric)
        for level in levels
        for heading, metric in (
            ("Control rows", "flag_rate_marked"),
            ("Other rows", "flag_rate_unmarked"),
        )
    ]
    return _method_grid(
        s, columns, spans=[(pct(level), 2) for level in levels], group_heading="Control"
    )


def table_attribution(out: Path, dataset: str) -> str | None:
    """Share of flagged corrupted rows blamed on a changed column (script 05),
    genuine cohort, with the rate of a column drawn at random."""
    raw = _detection(out, dataset)
    if raw is None:
        return None
    raw = raw[
        (raw["cohort"] == "real")
        & (raw["kind"] == "error")
        & raw["attribution_accuracy"].notna()
    ]
    if raw.empty:
        return None
    s = seed_summary(
        raw,
        ["corruption", "level", "method"],
        ["attribution_accuracy", "attribution_random"],
        decimals=6,
    )
    levels = sorted(s["level"].unique())
    columns = [(pct(lv), {"level": lv}, "attribution_accuracy") for lv in levels]

    def random_row(part):
        return ["", "Random column"] + [
            fmt(part.loc[part["level"] == lv, "attribution_random_mean"].mean())
            for lv in levels
        ]

    return _method_grid(s, columns, random_row)


def table_genuine_flags(out: Path, datasets: list[str]) -> str | None:
    """Measured false-rejection rate per method on untouched genuine rows, and
    the share of HIF's flags raised by each layer (script 05)."""
    parts = []
    for d in datasets:
        frr = read(out / f"detection_{d}_genuine_frr.csv")
        if frr is not None:
            parts.append(applicable_detectors(frr, d).assign(dataset=d))
    if not parts:
        return None
    frr = pd.concat(parts, ignore_index=True)
    present = [d for d in datasets if d in set(frr["dataset"])]
    hif = frr[frr["method"] == "HIF"].copy()
    # script 05 leaves the count of a layer that flagged nothing empty: it is 0
    counts = ["hif_flags_lse", "hif_flags_nic", "hif_flags_rules"]
    hif[counts] = hif[counts].fillna(0)
    total = hif[counts].sum(axis=1)
    for layer in ("lse", "nic", "rules"):
        hif[f"share_{layer}"] = (hif[f"hif_flags_{layer}"] / total).where(total > 0)
    s = seed_summary(frr, ["dataset", "method"], ["frr"], decimals=6)
    layers = seed_summary(
        hif, ["dataset"], ["share_lse", "share_nic", "share_rules"], decimals=6
    ).set_index("dataset")
    rows = []
    for m in [m for m in METHODS if m in set(s["method"])]:
        row = [label(METHODS, m)]
        for d in present:
            f = s[(s["dataset"] == d) & (s["method"] == m)]
            row.append(cell(f.iloc[0], "frr") if len(f) else "--")
        rows.append(row)
    breaks = [len(rows)]
    for layer, name in (("lse", "LSE"), ("nic", "NIC"), ("rules", "Rules")):
        rows.append(
            [f"HIF flags from {name}"]
            + [
                cell(layers.loc[d], f"share_{layer}") if d in layers.index else "--"
                for d in present
            ]
        )
    header = ["", *(label(DATASETS, d) for d in present)]
    return tabular(header, rows, "l" + "c" * len(present), breaks)


def table_ablation_detection(
    out: Path, dataset: str = "census_acs", metric: str = "roc_auc"
) -> str | None:
    """Layer and aggregator ablation for detection at ``TOP_LEVEL`` (script 06):
    the measured false-rejection rate and ``metric`` per error type."""
    raw = read(out / f"ablation_detection_{dataset}_raw.csv")
    if raw is None:
        return None
    per_fit = raw.drop_duplicates(["seed", "variant"])
    frr = seed_summary(per_fit, ["variant"], ["genuine_frr"], decimals=6).set_index(
        "variant"
    )
    top = raw[raw["level"] == TOP_LEVEL]
    s = seed_summary(top, ["variant", "corruption"], [metric], decimals=6)
    corruptions = [c for c in CORRUPTIONS if c in set(s["corruption"])]
    rows, breaks = [], []
    for v in [v for v in VARIANTS if v in set(s["variant"])]:
        if v == "Full (arithmetic)":
            breaks.append(len(rows))
        sub = s[s["variant"] == v].set_index("corruption")
        row = [v, cell(frr.loc[v], "genuine_frr") if v in frr.index else "--"]
        row += [
            cell(sub.loc[c], metric) if c in sub.index else "--" for c in corruptions
        ]
        rows.append(row)
    header = [
        "Variant",
        "FRR",
        *(stack(*label(CORRUPTIONS, c).split(" ", 1)) for c in corruptions),
    ]
    return tabular(header, rows, "l" + "c" * (len(header) - 1), breaks)


def table_ablation_utility(out: Path, dataset: str, generator: str) -> str | None:
    """Layer and aggregator ablation for downstream utility (script 06)."""
    raw = read(out / f"ablation_utility_{dataset}_{generator}_raw.csv")
    if raw is None:
        return None
    s = seed_summary(
        raw, ["variant"], ["retention", "test_frr", "f1_hif", "f1_random"], decimals=6
    )
    d = paired(raw, ["variant"], "f1_hif", "f1_random", "d_random").set_index("variant")
    s = ordered(s, "variant", VARIANTS)
    rows, breaks = [], []
    for _, r in s.iterrows():
        if r["variant"] == "Full (arithmetic)":
            breaks.append(len(rows))
        rows.append(
            [
                r["variant"],
                cell(r, "retention", digits=1, scale=100),
                cell(r, "test_frr"),
                cell(r, "f1_hif"),
                cell(r, "f1_random"),
                delta_cell(d.loc[r["variant"]], "d_random"),
            ]
        )
    full = raw.drop_duplicates("seed")
    rows.append(
        [
            "Unfiltered",
            "100.0",
            "--",
            fmt(full["f1_full"].mean(), full["f1_full"].sem()),
            "--",
            "--",
        ]
    )
    rows.append(
        [
            "Trained on real",
            "--",
            "--",
            fmt(full["f1_real"].mean(), full["f1_real"].sem()),
            "--",
            "--",
        ]
    )
    breaks.append(len(rows) - 2)
    header = [
        "Variant",
        r"Retention (\%)",
        "FRR (test)",
        "F1 filtered",
        "F1 random",
        r"$\Delta$ vs random",
    ]
    return tabular(header, rows, "lccccc", breaks)


def table_leakage_free(out: Path, configs: list[tuple[str, str, str]]) -> str | None:
    """Leakage-free utility (script 19): HIF and rule filters against the
    unfiltered cohort and a random filter of the same size.  The model trained
    on the real training records is given once, above the generator blocks,
    when it is the same for every block (the same dataset, target and seeds),
    and in each block otherwise."""
    header = [
        "Training data",
        stack("Retention", r"(\%)"),
        "F1",
        stack(r"$\Delta$F1 vs", "unfiltered"),
        stack(r"$\Delta$F1 vs", "random"),
    ]
    blocks, reals = [], []
    for dataset, target, generator in configs:
        raw = read(
            out
            / "leakage_free"
            / f"leakage_free_{dataset}_{generator}_{target}_raw.csv"
        )
        if raw is None:
            continue
        one = raw.assign(_g=0)
        base = seed_summary(one, ["_g"], ["f1_real", "f1_full"], decimals=6).iloc[0]
        real = ["Real training records", "--", cell(base, "f1_real"), "--", "--"]
        rows = [
            group_header(f"\\emph{{{label(GENERATORS, generator)}}}", len(header)),
            ["Unfiltered", "100.0", cell(base, "f1_full"), "--", "--"],
        ]
        for name, f1, rand, ret in (
            ("HIF filter", "f1_hif", "f1_random_hif", "retention_hif_pct"),
            ("Mined-rule filter", "f1_rules", "f1_random_rules", "retention_rules_pct"),
        ):
            s = seed_summary(one, ["_g"], [ret, f1], decimals=6).iloc[0]
            vs_full = paired(one, ["_g"], f1, "f1_full", "d").iloc[0]
            vs_random = paired(one, ["_g"], f1, rand, "d").iloc[0]
            rows.append(
                [
                    name,
                    cell(s, ret, digits=1),
                    cell(s, f1),
                    delta_cell(vs_full, "d"),
                    delta_cell(vs_random, "d"),
                ]
            )
        blocks.append(rows)
        reals.append(real)
    if not blocks:
        return None
    shared = all(r == reals[0] for r in reals)
    rows, breaks = ([reals[0]] if shared else []), []
    for real, block in zip(reals, blocks, strict=True):
        breaks.append(len(rows))
        rows += block if shared else [block[0], real, *block[1:]]
    return tabular(header, rows, "lcccc", breaks)


def table_label_noise(out: Path) -> str | None:
    """A label-noise filter (script 22) against the unfiltered cohort and
    against HIF, paired per seed; the unfiltered and HIF results themselves
    are in ``leakage_free``."""
    raw = read(out / "leakage_free" / "leakage_free_label_noise_raw.csv")
    if raw is None:
        return None
    header = [
        "Generator",
        stack("Retention", r"(\%)"),
        "F1",
        stack(r"$\Delta$F1 vs", "unfiltered"),
        stack(r"$\Delta$F1 vs", "HIF"),
    ]
    several = raw["dataset"].nunique() > 1
    rows = []
    for (dataset, generator), g in raw.groupby(["dataset", "generator"], sort=False):
        g = g.assign(_g=0)
        name = label(GENERATORS, generator)
        if several:
            name = f"{label(DATASETS, dataset)}, {name}"
        f1, ret = "f1_label_model", "retention_label_model_pct"
        s = seed_summary(g, ["_g"], [ret, f1], decimals=6).iloc[0]
        vs_full = paired(g, ["_g"], f1, "f1_full", "d").iloc[0]
        both = g.dropna(subset=["f1_hif", f1])
        vs_hif = paired(both, ["_g"], f1, "f1_hif", "d").iloc[0]
        rows.append(
            [
                name,
                cell(s, ret, digits=1),
                cell(s, f1),
                delta_cell(vs_full, "d"),
                delta_cell(vs_hif, "d"),
            ]
        )
    return tabular(header, rows, "lcccc")


def table_target_sweep(out: Path) -> str | None:
    """Utility change per target column (script 20).  Whether the target is a
    hub can differ between seeds, so the table gives the share of seeds in
    which it was one."""
    raw = read(out / "leakage_free" / "leakage_free_target_sweep_raw.csv")
    if raw is None:
        return None
    keys = ["dataset", "generator", "target"]
    d = paired(raw, keys, "f1_hif", "f1_full", "d")
    ret = seed_summary(raw, keys, ["retention_pct"], decimals=6)
    hub = raw.groupby(keys, as_index=False).agg(
        hub_seeds=("target_is_hub", "sum"), seeds=("target_is_hub", "size")
    )
    s = d.merge(ret, on=keys).merge(hub, on=keys)
    s = ordered(ordered(s, "generator", GENERATORS), "dataset", DATASETS)
    s["group"] = s["dataset"] + "/" + s["generator"]

    def row(r, first):
        return [
            label(DATASETS, r["dataset"]) if first else "",
            label(GENERATORS, r["generator"]) if first else "",
            r["target"].replace("_", r"\_"),
            f"{int(r['hub_seeds'])}/{int(r['seeds'])}",
            cell(r, "retention_pct", digits=1),
            delta_cell(r, "d"),
        ]

    rows, breaks = grouped_rows(s, "group", row)
    return tabular(
        [
            "Dataset",
            "Generator",
            "Target",
            stack("Hub", "(seeds)"),
            r"Retention (\%)",
            r"$\Delta$F1 vs unfiltered",
        ],
        rows,
        "lllccc",
        breaks,
    )


def table_withholding(out: Path) -> str | None:
    """Target-withholding control (script 21)."""
    raw = read(out / "leakage_free" / "leakage_free_target_withholding_raw.csv")
    if raw is None:
        return None
    arms = {
        "A_published": "Default",
        "B_no_hub": "Target not a hub",
        "C_blind": "Target removed",
    }
    d = paired(
        raw, ["dataset", "generator", "target", "arm"], "f1_filtered", "f1_full", "d"
    )
    ret = seed_summary(
        raw, ["dataset", "generator", "target", "arm"], ["retention_pct"], decimals=6
    )
    s = ordered(
        ordered(
            d.merge(ret, on=["dataset", "generator", "target", "arm"]), "arm", arms
        ),
        "generator",
        GENERATORS,
    )

    def row(r, first):
        return [
            label(GENERATORS, r["generator"]) if first else "",
            arms.get(r["arm"], r["arm"]),
            cell(r, "retention_pct", digits=1),
            delta_cell(r, "d"),
        ]

    rows, breaks = grouped_rows(s, "generator", row)
    return tabular(
        ["Generator", "Arm", r"Retention (\%)", r"$\Delta$F1 vs unfiltered"],
        rows,
        "llcc",
        breaks,
    )


def table_threshold(out: Path) -> str | None:
    """Utility across HIF's target false-rejection rate (script 10)."""
    raw = read(out / "threshold_utility_sensitivity_raw.csv")
    if raw is None:
        return None
    s = seed_summary(raw, ["target_frr"], ["retention", "filtered_f1"], decimals=6)
    d = paired(raw, ["target_frr"], "filtered_f1", "full_f1", "d").set_index(
        "target_frr"
    )
    rows = [
        [
            f"{r['target_frr']:.2f}",
            cell(r, "retention", digits=1),  # script 10 stores a percentage
            cell(r, "filtered_f1"),
            delta_cell(d.loc[r["target_frr"]], "d"),
        ]
        for _, r in s.iterrows()
    ]
    return tabular(
        [
            r"Target FRR $\alpha$",
            r"Retention (\%)",
            "F1 filtered",
            r"$\Delta$F1 vs unfiltered",
        ],
        rows,
        "cccc",
    )


def table_drift(out: Path) -> str | None:
    """Representation drift and group false-rejection gaps (script 18)."""
    s = read(out / "representation_drift_summary.csv")
    if s is None:
        return None
    s = ordered(ordered(s, "generator", GENERATORS), "dataset", DATASETS)
    s["group"] = s["dataset"] + "/" + s["attribute"]
    s = s.sort_values(["dataset", "attribute"], kind="stable")
    shown = set()

    def row(r, first):
        # the genuine rows and their HIF fit do not depend on the generator,
        # so the false-rejection gap is shown once per attribute
        new_dataset = r["dataset"] not in shown
        shown.add(r["dataset"])
        return [
            label(DATASETS, r["dataset"]) if first and new_dataset else "",
            r["attribute"] if first else "",
            label(GENERATORS, r["generator"]),
            cell(r, "retention", digits=1, scale=100),
            cell(r, "max_abs_shift_pp", digits=1),
            cell(r, "max_random_shift_pp", digits=1),
            cell(r, "frr_gap_genuine") if first else "",
        ]

    rows, breaks = grouped_rows(s, "group", row)
    header = [
        "Dataset",
        "Attribute",
        "Generator",
        stack("Retention", r"(\%)"),
        stack("Largest", "shift (pp)"),
        stack("Random", "filter (pp)"),
        stack("FRR gap", "(genuine)"),
    ]
    return tabular(header, rows, "lllcccc", breaks)


def table_dimensionality(out: Path, metric: str, dataset: str = "credit") -> str | None:
    """The measured false-rejection rate (``genuine_frr``) or the ROC-AUC at
    ``TOP_LEVEL`` averaged over error types (``roc_auc``) per width and
    aggregator (script 25)."""
    raw = read(out / f"aggregator_dimensionality_{dataset}_raw.csv")
    if raw is None:
        return None
    raw = raw.assign(
        agg=raw["variant"]
        .str.extract(r"\((\w+)\)", expand=False)
        .fillna(raw["variant"])
    )
    aggs = [a for a in AGGREGATORS if a in set(raw["agg"])]
    if metric == "genuine_frr":
        per_seed = raw.drop_duplicates(["seed", "width", "agg"])
    else:
        top = raw[raw["level"] == TOP_LEVEL]
        per_seed = top.groupby(["seed", "width", "agg"], as_index=False)[
            metric
        ].mean()  # mean over error types
    s = seed_summary(per_seed, ["width", "agg"], [metric], decimals=6)
    rows = []
    for w in sorted(s["width"].unique()):
        sub = s[s["width"] == w].set_index("agg")
        rows.append(
            [str(int(w))]
            + [cell(sub.loc[a], metric) if a in sub.index else "--" for a in aggs]
        )
    return tabular(["Columns", *aggs], rows, "c" + "c" * len(aggs))


RULE_ERRORS = ["marginal_resampling", "conditional_swap", "imputation_artifact"]
PENALTIES = {"veto": "veto", "surprise": r"$-\log(1-c)$"}


def _rule_summary(out: Path) -> pd.DataFrame | None:
    raw = read(out / "rule_calibration_raw.csv")
    if raw is None:
        return None
    metrics = ["n_rules", "any_rule_violated_rate", "rule_layer_rate", "hif_frr"]
    metrics += [f"{c}_{m}" for c in RULE_ERRORS for m in ("recall", "roc_auc")]
    s = seed_summary(raw, ["dataset", "penalty"], metrics, decimals=6)
    return ordered(ordered(s, "penalty", PENALTIES), "dataset", DATASETS)


def table_rules(out: Path) -> str | None:
    """Rule calibration on genuine rows: how often any mined rule is broken,
    how often the rule layer and HIF flag, per penalty (script 23)."""
    s = _rule_summary(out)
    if s is None:
        return None

    def row(r, first):
        return [
            label(DATASETS, r["dataset"]) if first else "",
            PENALTIES.get(r["penalty"], r["penalty"]),
            cell(r, "n_rules", digits=1),
            cell(r, "any_rule_violated_rate"),
            cell(r, "rule_layer_rate"),
            cell(r, "hif_frr"),
        ]

    rows, breaks = grouped_rows(s, "dataset", row)
    header = [
        "Dataset",
        "Penalty",
        "Rules",
        stack("Any rule", "broken"),
        stack("Rule layer", "flags"),
        "HIF FRR",
    ]
    return tabular(header, rows, "llcccc", breaks)


def table_rule_detection(out: Path) -> str | None:
    """Detection with the veto and the surprise penalty (script 23)."""
    s = _rule_summary(out)
    if s is None:
        return None
    rows, breaks = [], []
    for d in [d for d in DATASETS if d in set(s["dataset"])] + [
        d for d in s["dataset"].unique() if d not in DATASETS
    ]:
        sub = s[s["dataset"] == d].set_index("penalty")
        breaks.append(len(rows))
        for i, c in enumerate(RULE_ERRORS):
            row = [label(DATASETS, d) if i == 0 else "", label(CORRUPTIONS, c)]
            for m in ("recall", "roc_auc"):
                row += [
                    cell(sub.loc[p], f"{c}_{m}") if p in sub.index else "--"
                    for p in PENALTIES
                ]
            rows.append(row)
    header = ["Dataset", "Error type"]
    header += [PENALTIES[p] for _ in ("recall", "roc_auc") for p in PENALTIES]
    spans = [("", 1), ("", 1), ("Recall", len(PENALTIES)), ("ROC-AUC", len(PENALTIES))]
    return tabular(header, rows, "llcccc", breaks, spans)


def table_rule_check(out: Path) -> str | None:
    """Pooled rule calibration on fresh genuine rows (23)."""
    s = read(out / "rule_calibration_check.csv")
    if s is None:
        return None
    s = ordered(s, "dataset", DATASETS)
    rows = [
        [
            label(DATASETS, r["dataset"]),
            str(int(r["rules"])),
            str(int(r["fresh_matches"])),
            str(int(r["observed_violations"])),
            f"{r['expected_by_holdout_confidence']:.1f}",
            f"{r['expected_by_mining_confidence']:.1f}",
        ]
        for _, r in s.iterrows()
    ]
    header = [
        "Dataset",
        "Rules",
        "Matches",
        "Violations",
        stack("Expected", "(held-out $c$)"),
        stack("Expected", "(mining $c$)"),
    ]
    return tabular(header, rows, "lccccc")


def _median_range(values: pd.Series, digits: int) -> str:
    """Median with [min, max] of one per-rule statistic."""
    lo, mid, hi = (
        num(v, digits) for v in (values.min(), values.median(), values.max())
    )
    return f"{mid} [{lo}, {hi}]"


def table_rule_stats(out: Path) -> str | None:
    """Per-rule statistics of the mined rules, summarised per dataset over
    rules and seeds (script 23): support on the mining rows, matches and
    smoothed confidence on the withheld rows."""
    d = read(out / "rule_calibration_rules.csv")
    if d is None:
        return None
    rows = []
    for dataset in [k for k in DATASETS if k in set(d["dataset"])]:
        g = d[d["dataset"] == dataset]
        rows.append(
            [
                label(DATASETS, dataset),
                str(len(g)),
                _median_range(g["support"], 3),
                _median_range(g["holdout_matches"], 0),
                _median_range(g["holdout_confidence"], 2),
                num((g["holdout_confidence"] < 1).mean(), 2),
            ]
        )
    header = [
        "Dataset",
        "Rules",
        "Support",
        stack("Held-out", "matches"),
        stack("Held-out", "confidence"),
        stack("Held-out", "$c < 1$"),
    ]
    return tabular(header, rows, "lccccc")


def table_hyperparameters(out: Path, dataset: str) -> str | None:
    """HIF's sensitivity to its hyperparameters (script 07)."""
    raw = read(out / f"hyperparameter_sensitivity_{dataset}_raw.csv")
    if raw is None:
        return None
    names = {
        "hif_hubs": "Hubs $K$",
        "confidence_percentile": "Floor percentile",
        "target_frr": r"Target FRR $\alpha$",
    }
    s = seed_summary(
        raw,
        ["sweep", "value"],
        ["recall", "false_rejection_rate", "hif_score"],
        decimals=6,
    )

    def row(r, first):
        v = r["value"]
        return [
            names.get(r["sweep"], r["sweep"]) if first else "",
            f"{v:g}",
            cell(r, "recall"),
            cell(r, "false_rejection_rate"),
            cell(r, "hif_score"),
        ]

    rows, breaks = grouped_rows(s, "sweep", row)
    return tabular(
        ["Parameter", "Value", "Recall", "FRR", "Pass rate"], rows, "lcccc", breaks
    )


def table_convergence(out: Path) -> str | None:
    """Generator convergence and copying checks (script 24)."""
    raw = read(out / "generator_convergence.csv")
    if raw is None:
        return None
    metrics = [
        "loss_tail_change",
        "share_at_min_or_max",
        "real_share",
        "exact_copy_rate",
        "closer_than_real",
        "alpha_precision",
        "beta_recall",
    ]
    s = seed_summary(raw, ["dataset", "generator"], metrics, decimals=6)
    s = ordered(ordered(s, "generator", GENERATORS), "dataset", DATASETS)

    def row(r, first):
        return [
            label(DATASETS, r["dataset"]) if first else "",
            label(GENERATORS, r["generator"]),
            *(cell(r, m) for m in metrics),
        ]

    rows, breaks = grouped_rows(s, "dataset", row)
    header = [
        "Dataset",
        "Generator",
        stack("Loss tail", "change"),
        stack("At range", "limit"),
        stack("Real", "share"),
        stack("Exact", "copies"),
        stack("Closer", "than real"),
        r"$\alpha$-prec.",
        r"$\beta$-rec.",
    ]
    return tabular(header, rows, "ll" + "c" * len(metrics), breaks)


def _identity_detail(out: Path) -> pd.DataFrame | None:
    s = read(out / "identity_violation_detail_summary.csv")
    if s is None:
        return None
    return ordered(ordered(s, "generator", GENERATORS), "dataset", DATASETS)


def table_identity_size(out: Path) -> str | None:
    """HIF recall on identity-violating rows by the size of the violation
    (largest relative error) and the share of caught rows whose blamed column
    belongs to a violated identity (script 26), with the share a column drawn
    at random would reach; "--" where every seed has fewer than ten such
    rows."""
    s = _identity_detail(out)
    if s is None:
        return None
    size = [f"recall_size{k}" for k in range(4)]

    def chance(r: pd.Series) -> str:
        value = r.get("attribution_chance_mean", np.nan)
        return "--" if pd.isna(value) else f"{value:.2f}"

    def make_row(r: pd.Series, first: bool) -> list[str]:
        return [
            label(DATASETS, r["dataset"]) if first else "",
            label(GENERATORS, r["generator"]),
            *(cell(r, m) for m in size),
            cell(r, "recall"),
            cell(r, "attribution"),
            chance(r),
        ]

    rows, breaks = grouped_rows(s, "dataset", make_row)
    header = [
        "Dataset",
        "Generator",
        "$10^{-3}$--$10^{-2}$",
        "$10^{-2}$--$0.1$",
        "$0.1$--$1$",
        "$>1$",
        "All",
        "HIF",
        "Chance",
    ]
    spans = [
        ("", 2),
        ("Recall by largest relative error", 5),
        ("Blamed column", 2),
    ]
    return tabular(header, rows, "ll" + "c" * 7, breaks, spans)


def table_pairing(out: Path) -> str | None:
    """The branch--city pairing of Supermarket Sales (script 26): share of
    rows with a pairing no real row has, HIF recall on them, the share of
    caught rows blamed on branch or city, and the ROC-AUC of HIF's score and
    of each layer's p-value for the broken pairing."""
    s = _identity_detail(out)
    if s is None or "pairing_rate_mean" not in s:
        return None
    s = s[s["pairing_rate_mean"].notna()]
    metrics = [
        "pairing_rate",
        "pairing_recall",
        "pairing_attribution",
        "pairing_auc_hif",
        "pairing_auc_lse",
        "pairing_auc_nic",
        "pairing_auc_rules",
    ]
    rows = [
        [label(GENERATORS, r["generator"]), *(cell(r, m) for m in metrics)]
        for _, r in s.iterrows()
    ]
    header = [
        "Generator",
        stack("Broken", "pairing"),
        "Recall",
        stack("Blamed", "branch/city"),
        "HIF",
        "LSE",
        "NIC",
        "Rules",
    ]
    spans = [("", 4), ("ROC-AUC", 4)]
    return tabular(header, rows, "l" + "c" * 7, None, spans)


CORRELATION_METRICS = {
    "ks_complement": "KS complement",
    "association_similarity": "Association similarity",
    "alpha_precision": "$\\alpha$-precision",
}


def table_fidelity_correlation(out: Path) -> str | None:
    """Spearman correlation between each cohort-level metric and the HIF pass
    rate over the generator--dataset cells (script 27), with its bootstrap
    95% interval over cells; within a dataset five cells give no interval."""
    s = read(out / "fidelity_integrity_correlation.csv")
    if s is None:
        return None
    scopes = list(dict.fromkeys(s["scope"]))
    rows = []
    for scope in scopes:
        g = s[s["scope"] == scope].set_index("metric")
        name = scope
        if scope.startswith("within "):
            name = "Within " + label(DATASETS, scope.removeprefix("within "))
        elif scope == "all":
            name = "All cells"
        else:
            name = scope[0].upper() + scope[1:]
        row = [f"{name} ({int(g['n_cells'].iloc[0])})"]
        for m in CORRELATION_METRICS:
            r = g.loc[m]
            row.append(
                fmt_delta(r["spearman_rho"], r["ci_low"], r["ci_high"], 2).replace(
                    "+", ""
                )
            )
        rows.append(row)
    header = ["Cells", *CORRELATION_METRICS.values()]
    return tabular(header, rows, "l" + "c" * len(CORRELATION_METRICS))


def table_stock_sdv(out: Path) -> str | None:
    """Stock SDV Gaussian copula on the identity datasets (script 17); one
    column per dataset."""
    raw = read(out / "stock_sdv_audit_raw.csv")
    if raw is None:
        return None
    metrics = {
        "ks_complement": "KS complement",
        "base_violation_rate": "Rows violating an identity",
        "flag_rate": "Rows flagged by HIF",
        "confirmation_rate_flagged": "Violating, among flagged",
        "confirmation_rate_unflagged": "Violating, among unflagged",
        "spearman_score_severity": "Spearman ($1-V$, violation size)",
    }
    s = ordered(
        seed_summary(raw, ["dataset"], list(metrics), decimals=6), "dataset", DATASETS
    )
    rows = [
        [name, *(cell(r, m) for _, r in s.iterrows())] for m, name in metrics.items()
    ]
    return tabular(
        ["", *(label(DATASETS, d) for d in s["dataset"])], rows, "l" + "c" * len(s)
    )


def table_scalability(out: Path) -> str | None:
    s = read(out / "scalability_benchmark.csv")
    if s is None:
        return None
    rows = [
        [
            f"{int(r['audit_records']):,}",
            f"{r['fit_seconds']:.1f}",
            fmt(r["score_seconds_mean"], r["score_seconds_sd"], 1),
            f"{r['seconds_per_10k']:.2f}",
        ]
        for _, r in s.iterrows()
    ]
    return tabular(
        ["Audited rows", "Fit (s)", "Score (s, mean $\\pm$ SD)", "s per 10k rows"],
        rows,
        "rccc",
    )


def table_sample_complexity(out: Path) -> str | None:
    """Detectability floors at HIF's hub-conditioned sample sizes (script 11)."""
    s = read(out / "sample_complexity_bounds.csv")
    if s is None:
        return None
    s = ordered(s, "dataset", DATASETS)
    rows = [
        [
            label(DATASETS, r["dataset"]),
            f"{int(r['n_rows']):,}",
            f"{r['median_n_cell']:g}",
            f"{int(r['min_n_cell'])}",
            num(r["median_eps_cell"]),
            num(r["worst_eps_cell"]),
            num(r["eps_joint"]),
        ]
        for _, r in s.iterrows()
    ]
    return tabular(
        [
            "Dataset",
            "Rows",
            r"Median $n_{\mathrm{cell}}$",
            r"Min $n_{\mathrm{cell}}$",
            r"Median $\varepsilon_{\mathrm{cell}}$",
            r"Worst $\varepsilon_{\mathrm{cell}}$",
            r"$\varepsilon_{\mathrm{joint}}$",
        ],
        rows,
        "lrrrccc",
    )


def p_value(p: float) -> str:
    if not np.isfinite(p):
        return "--"
    return "$<0.0001$" if p < 0.0001 else f"{p:.4f}"


ERROR_LABELS = {
    "marginal_resampling": "Marginal resampling",
    "conditional_swap": "Conditional swap",
    "imputation_artifact": "Imputation artefact",
}
PAIRED_BASELINES = {"FRaC": "FRaC", "ALSO": "ALSO", "GMM": "Gaussian mixture"}


def table_detection_paired(out: Path, metric: str = "roc_auc") -> str | None:
    """HIF minus each learned baseline in ``metric``, paired by seed, with
    95% t-intervals (script 28); positive values favour HIF."""
    s = read(out / "detection_paired_differences.csv")
    if s is None:
        return None
    s = s[s["metric"] == metric]
    rows, breaks = [], []
    for dataset in [d for d in DATASETS if d in set(s["dataset"])]:
        breaks.append(len(rows))
        d = s[s["dataset"] == dataset]
        first = True
        for error in ERROR_LABELS:
            for level in sorted(d["level"].unique()):
                g = d[(d["corruption"] == error) & (d["level"] == level)]
                if g.empty:
                    continue
                cells = []
                for b in PAIRED_BASELINES:
                    hit = g[g["baseline"] == b]
                    cells.append(
                        fmt_delta(*hit.iloc[0][["mean", "ci_low", "ci_high"]])
                        if len(hit)
                        else "--"
                    )
                rows.append(
                    [
                        label(DATASETS, dataset) if first else "",
                        ERROR_LABELS[error],
                        pct(level),
                        *cells,
                    ]
                )
                first = False
    header = ["Dataset", "Error type", "Corrupted", *PAIRED_BASELINES.values()]
    spans = [("", 3), ("HIF $-$ baseline", len(PAIRED_BASELINES))]
    return tabular(header, rows, "lll" + "c" * len(PAIRED_BASELINES), breaks, spans)


def table_identity_paired(out: Path) -> str | None:
    """HIF minus each learned baseline in recall on the identity-violating
    synthetic records, paired by seed, with 95% t-intervals (script 28)."""
    s = read(out / "identity_paired_differences.csv")
    if s is None:
        return None
    s = s[s["metric"] == "recall"]
    s = ordered(ordered(s, "generator", GENERATORS), "dataset", DATASETS)
    rows, breaks = [], []
    for dataset, d in s.groupby("dataset", sort=False):
        breaks.append(len(rows))
        for k, (generator, g) in enumerate(d.groupby("generator", sort=False)):
            cells = []
            for b in PAIRED_BASELINES:
                hit = g[g["baseline"] == b]
                cells.append(
                    fmt_delta(*hit.iloc[0][["mean", "ci_low", "ci_high"]])
                    if len(hit)
                    else "--"
                )
            rows.append(
                [
                    label(DATASETS, dataset) if k == 0 else "",
                    label(GENERATORS, generator),
                    *cells,
                ]
            )
    header = ["Dataset", "Generator", *PAIRED_BASELINES.values()]
    spans = [("", 2), ("HIF $-$ baseline, recall", len(PAIRED_BASELINES))]
    return tabular(header, rows, "ll" + "c" * len(PAIRED_BASELINES), breaks, spans)


def table_calibration_conditional(out: Path) -> str | None:
    """Calibration size n, k = floor(alpha (n+1)), the attainable rate
    k/(n+1), the 95% range of the false-rejection probability of a single
    audit (Beta(k, n+1-k)), the range it implies for the rate measured on m
    genuine records, and the measured rate over seeds (script 29)."""
    s = read(out / "calibration_conditional.csv")
    if s is None:
        return None
    names = {"detection": "Detection", "generator audit reference": "Generator audit"}
    rows = [
        [
            names.get(r["experiment"], r["experiment"]),
            label(DATASETS, r["dataset"]),
            str(int(r["n_cal"])),
            str(int(r["k"])),
            num(r["attainable"]),
            f"{num(r['beta_q025'])}--{num(r['beta_q975'])}",
            str(int(r["n_eval"])),
            f"{num(r['measured_q025'])}--{num(r['measured_q975'])}",
            num(r["frr_mean"]),
            f"{num(r['frr_min'])}--{num(r['frr_max'])}",
            f"{int(round(r['share_seeds_in_range'] * r['n_seeds']))}/{int(r['n_seeds'])}",
        ]
        for _, r in s.iterrows()
    ]
    header = [
        "Experiment",
        "Dataset",
        "$n$",
        "$k$",
        "$k/(n+1)$",
        stack("Single-audit", "95\\% range"),
        "$m$",
        stack("Predicted", "95\\% range"),
        stack("Measured", "mean"),
        stack("Measured", "range"),
        stack("Seeds in", "range"),
    ]
    return tabular(header, rows, "llrrccrcccc")


def table_multiple_comparisons(out: Path) -> str | None:
    s = read(out / "multiple_comparisons.csv")
    if s is None:
        return None
    s = s[s["n"] >= 3]
    s = ordered(ordered(s, "generator", GENERATORS), "dataset", DATASETS)

    def row(r, first):
        return [
            label(DATASETS, r["dataset"]) if first else "",
            label(GENERATORS, r["generator"]),
            fmt_delta(r["delta"], r["ci_low"], r["ci_high"]),
            f"{num(r['t_stat'], 2, sign=True)} ({int(r['df'])})"
            if np.isfinite(r["t_stat"])
            else "--",
            "$<0.0001$" if r["p_ttest"] < 0.0001 else f"{r['p_ttest']:.4f}",
            f"{r['p_wilcoxon']:.4f}" if np.isfinite(r["p_wilcoxon"]) else "--",
            num(r["cohens_d"], 2, sign=True) if np.isfinite(r["cohens_d"]) else "--",
            "yes" if r["sig_bonf"] else "no",
            p_value(r["p_holm"]) if "p_holm" in r else "--",
        ]

    rows, breaks = grouped_rows(s, "dataset", row)
    return tabular(
        [
            "Dataset",
            "Generator",
            r"$\Delta$F1 (HIF $-$ unfiltered)",
            "$t$ (df)",
            "$p$ ($t$)",
            "$p$ (Wilcoxon)",
            "$d_z$",
            "Bonferroni",
            "$p$ (Holm)",
        ],
        rows,
        "llccccccc",
        breaks,
    )


# --------------------------------------------------------------------------


LEAKAGE_FREE = [("census_acs", "household_income", g) for g in ("ctgan", "vine")]

# output name -> table; each returns None when its inputs are missing
TABLES: dict[str, Callable[[Path], str | None]] = {
    "architecture": table_architecture,
    "architecture_layers": table_layers,
    "identity_hif": table_identity_hif,
    # every method, one table per dataset (a single one exceeds a page)
    "identity_all_online_purchases": lambda o: table_identity(
        o, datasets=["online_purchases"]
    ),
    "identity_all_supermarket_sales": lambda o: table_identity(
        o, datasets=["supermarket_sales"]
    ),
    "identity_layers": table_identity_layers,
    "detection_census_acs": lambda o: table_detection(o, "census_acs"),
    "detection_online_purchases": lambda o: table_detection(o, "online_purchases"),
    "detection_census_acs_f1": lambda o: table_detection_levels(o, "census_acs", "f1"),
    "detection_census_acs_prauc": lambda o: table_detection_levels(
        o, "census_acs", "pr_auc"
    ),
    "detection_online_purchases_f1": lambda o: table_detection_levels(
        o, "online_purchases", "f1"
    ),
    "controls_census_acs": lambda o: table_controls(o, "census_acs"),
    "attribution_census_acs": lambda o: table_attribution(o, "census_acs"),
    "attribution_online_purchases": lambda o: table_attribution(o, "online_purchases"),
    "genuine_flags": lambda o: table_genuine_flags(
        o, ["census_acs", "online_purchases"]
    ),
    "ablation_detection": table_ablation_detection,
    "ablation_detection_recall": lambda o: table_ablation_detection(o, metric="recall"),
    "ablation_utility_ctgan": lambda o: table_ablation_utility(
        o, "census_acs", "ctgan"
    ),
    "ablation_utility_gaussian_copula": lambda o: table_ablation_utility(
        o, "census_acs", "gaussian_copula"
    ),
    "leakage_free": lambda o: table_leakage_free(o, LEAKAGE_FREE),
    "label_noise": table_label_noise,
    "target_sweep": table_target_sweep,
    "target_withholding": table_withholding,
    "threshold_utility": table_threshold,
    "drift": table_drift,
    "dimensionality_frr": lambda o: table_dimensionality(o, "genuine_frr"),
    "dimensionality_auc": lambda o: table_dimensionality(o, "roc_auc"),
    "rule_calibration": table_rules,
    "rule_detection": table_rule_detection,
    "rule_check": table_rule_check,
    "rule_stats": table_rule_stats,
    "hyperparameters_census_acs": lambda o: table_hyperparameters(o, "census_acs"),
    "hyperparameters_adult": lambda o: table_hyperparameters(o, "adult"),
    "convergence": table_convergence,
    "stock_sdv": table_stock_sdv,
    "scalability": table_scalability,
    "multiple_comparisons": table_multiple_comparisons,
    "detection_paired": table_detection_paired,
    "calibration_conditional": table_calibration_conditional,
    "sample_complexity": table_sample_complexity,
    "identity_size": table_identity_size,
    "identity_paired": table_identity_paired,
    "pairing": table_pairing,
    "fidelity_correlation": table_fidelity_correlation,
}


def all_tables(out: Path) -> dict[str, str | None]:
    """Every table, by output name (None: inputs missing)."""
    return {name: make(out) for name, make in TABLES.items()}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[1])
    parser.add_argument("--outputs", default="outputs")
    parser.add_argument("--dest", default="outputs/tables")
    args = parser.parse_args()

    out, dest = Path(args.outputs), Path(args.dest)
    dest.mkdir(parents=True, exist_ok=True)
    written, skipped, failed = [], [], []
    for name, make in TABLES.items():
        try:  # one malformed input must not stop the other tables
            tex = make(out)
        except Exception as error:  # noqa: BLE001 - reported below, exit status 1
            failed.append(f"{name} ({type(error).__name__}: {error})")
            continue
        if tex is None:
            skipped.append(name)
            continue
        (dest / f"{name}.tex").write_text(tex)
        written.append(name)
    print(f"wrote {len(written)} tables to {dest}")
    if skipped:
        print("skipped (inputs missing):", ", ".join(skipped))
    for line in failed:
        print("FAILED:", line, file=sys.stderr)
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
