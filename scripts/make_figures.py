"""
Figures of the results, from the files in ``outputs/``.

* ``fidelity_vs_integrity.pdf``: per generator and dataset, the mean KS
  complement of the synthetic cohort (script 03) against its HIF pass rate,
  with the pass-rate range of held-out real records (script 14) as reference.
* ``detection.pdf``: ROC-AUC of every method per error type, errors planted
  into 40% of the genuine records of Census ACS and Online Purchases
  (script 05).
* ``layer_rejections.pdf``: share of each generator's records that each HIF
  layer rejects at its own calibrated threshold (script 03).
* ``dimensionality.pdf``: measured false-rejection rate and ROC-AUC per
  aggregator as the number of columns of Credit Default grows (script 25).
* ``filtering_effects.pdf``: change in macro-F1 from HIF filtering with its
  95% interval, for every generator and dataset with a target (script 18).

Means are over seeds; error bars are standard errors unless stated otherwise.
The per-seed summaries are those of ``make_tables.py``, so the figures and
the tables agree.

Run:
    python scripts/make_figures.py [--outputs outputs] [--dest outputs/figures]
"""

from __future__ import annotations

import argparse
import sys
from collections.abc import Callable
from pathlib import Path

import pandas as pd

from _exp_utils import seed_summary

GENERATORS = {
    "gaussian": "Gaussian copula",
    "vine": "Vine copula",
    "ctgan": "CTGAN",
    "tvae": "TVAE",
    "tabddpm": "TabDDPM",
}
# categorical slots in fixed order (colour-blind checked); every figure also
# encodes identity by marker shape, position or label, never by colour alone
COLORS = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac"]
INK, MUTED, GRID, BAND = "#191919", "#666666", "#eeeeee", "#d9d9d9"
# the copulas without their family name, where labels are crowded
SHORT_GENERATORS = {**GENERATORS, "gaussian": "Gaussian", "vine": "Vine"}
DATASETS = {
    "census_acs": ("Census ACS", "o"),
    "adult": ("Adult", "s"),
    "credit": ("Credit", "D"),
    "online_purchases": ("Online Purchases", "^"),
    "supermarket_sales": ("Supermarket Sales", "v"),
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
}
LAYERS = {
    "lse_violation_rate": "LSE",
    "nic_violation_rate": "NIC",
    "rule_violation_rate": "Rules",
}
# the product flags exactly the rows the geometric mean flags (it is a
# monotone transform of it), so it is left out of the dimensionality plot
AGGREGATORS = {
    "geometric": ("Geometric", "o"),
    "arithmetic": ("Arithmetic", "s"),
    "harmonic": ("Harmonic", "D"),
    "min": ("Minimum", "v"),
    "vote": ("Majority vote", "^"),
}
TOP_LEVEL = 0.4
ALPHA = 0.05
FULL_WIDTH, COLUMN_WIDTH = 7.0, 3.35  # inches, two-column journal layout


def _pyplot():
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams.update(
        {
            "font.size": 8,
            "axes.edgecolor": MUTED,
            "axes.labelcolor": INK,
            "axes.titlesize": 8,
            "xtick.color": MUTED,
            "ytick.color": MUTED,
            "xtick.labelcolor": INK,
            "ytick.labelcolor": INK,
            "legend.frameon": False,
            "pdf.fonttype": 42,
        }
    )
    return plt


def _axes_style(ax, grid_axis: str = "both") -> None:
    ax.grid(color=GRID, lw=0.5, zorder=0, axis=grid_axis)
    ax.set_axisbelow(True)
    ax.spines[["top", "right"]].set_visible(False)


def _save(fig, dest: Path, name: str) -> Path:
    import matplotlib.pyplot as plt

    dest.mkdir(parents=True, exist_ok=True)
    path = dest / f"{name}.pdf"
    fig.savefig(path, metadata={"CreationDate": None})  # reruns are identical
    fig.savefig(path.with_suffix(".png"), dpi=200)
    plt.close(fig)
    return path


def _read(path: Path) -> pd.DataFrame | None:
    return pd.read_csv(path) if path.exists() else None


# --------------------------------------------------------------------------


def fidelity_vs_integrity(out: Path, dest: Path) -> Path | None:
    raw = _read(out / "full_benchmark.csv")
    if raw is None:
        return None
    plt = _pyplot()
    from matplotlib.lines import Line2D

    s = raw.groupby(["dataset", "generator"], as_index=False)[
        ["ks_complement", "hif_score"]
    ].mean()
    fig, ax = plt.subplots(figsize=(COLUMN_WIDTH, 2.9))

    real = _read(out / "real_data_reference.csv")
    if real is not None:
        held = real.loc[real["split"] == "held_out", "hif_score_mean"]
        ax.axhspan(held.min(), held.max(), color=BAND, lw=0, zorder=0)
        ax.text(
            0.705,
            held.min() - 0.015,
            "real records (held out)",
            color=MUTED,
            fontsize=7,
            va="top",
        )

    for color, gen in zip(COLORS, GENERATORS, strict=True):
        for ds, (_, marker) in DATASETS.items():
            hit = s[(s["generator"] == gen) & (s["dataset"] == ds)]
            if hit.empty:
                continue
            ax.scatter(
                hit["ks_complement"],
                hit["hif_score"],
                s=30,
                marker=marker,
                color=color,
                edgecolor=INK,
                linewidth=0.6,
                zorder=3,
            )

    ax.set_xlabel("KS complement (marginal fidelity)")
    ax.set_ylabel("HIF pass rate")
    ax.set_xlim(0.70, 1.00)
    ax.set_ylim(-0.03, 1.03)
    _axes_style(ax)

    gen_handles = [
        Line2D(
            [],
            [],
            ls="",
            marker="o",
            color=c,
            markeredgecolor=INK,
            markeredgewidth=0.6,
            label=name,
        )
        for c, name in zip(COLORS, GENERATORS.values(), strict=True)
    ]
    ds_handles = [
        Line2D(
            [],
            [],
            ls="",
            marker=m,
            color="white",
            markeredgecolor=INK,
            markeredgewidth=0.6,
            label=name,
        )
        for name, m in DATASETS.values()
    ]
    fig.legend(
        handles=gen_handles + ds_handles,
        loc="lower center",
        ncol=2,
        fontsize=6.5,
        handletextpad=0.2,
        columnspacing=1.0,
        bbox_to_anchor=(0.55, 0.0),
    )
    fig.subplots_adjust(left=0.14, right=0.95, top=0.98, bottom=0.42)
    return _save(fig, dest, "fidelity_vs_integrity")


def detection(out: Path, dest: Path) -> Path | None:
    """One row of panels per dataset, one panel per error type; one dot per
    method with its standard error.  HIF is drawn in the accent colour, the
    other methods in grey, in the fixed order of the tables."""
    frames = {
        ds: _read(out / f"detection_{ds}_raw.csv")
        for ds in ("census_acs", "online_purchases")
    }
    frames = {ds: f for ds, f in frames.items() if f is not None}
    if not frames:
        return None
    plt = _pyplot()

    fig, axes = plt.subplots(
        len(frames),
        len(CORRUPTIONS),
        figsize=(FULL_WIDTH, 1.75 * len(frames) + 0.35),
        sharex=True,
        squeeze=False,
    )
    for i, (ds, raw) in enumerate(frames.items()):
        raw = raw[
            (raw["cohort"] == "real")
            & (raw["kind"] == "error")
            & (raw["level"] == TOP_LEVEL)
        ]
        s = seed_summary(raw, ["corruption", "method"], ["roc_auc"], decimals=6)
        # the rule checks test the identities, so they only apply where a
        # table has some
        methods = [
            m
            for m in METHODS
            if m in set(s["method"])
            and not (m == "Long et al. rules" and ds == "census_acs")
        ]
        y = {m: len(methods) - 1 - k for k, m in enumerate(methods)}
        for j, corruption in enumerate(CORRUPTIONS):
            ax = axes[i, j]
            part = s[s["corruption"] == corruption].set_index("method")
            ax.axvline(0.5, color=MUTED, lw=0.6, ls=(0, (3, 2)), zorder=1)
            for m in methods:
                if m not in part.index:
                    continue
                hif = m == "HIF"
                ax.errorbar(
                    part.loc[m, "roc_auc_mean"],
                    y[m],
                    xerr=part.loc[m, "roc_auc_sem"],
                    fmt="o",
                    ms=4.5 if hif else 3.5,
                    color=COLORS[0] if hif else MUTED,
                    mec=INK if hif else MUTED,
                    mew=0.6,
                    elinewidth=0.8,
                    capsize=0,
                    zorder=3,
                )
            ax.set_yticks(list(y.values()))
            ax.set_yticklabels(
                [METHODS[m] for m in methods] if j == 0 else [], fontsize=7
            )
            if j == 0:
                for tick, m in zip(ax.get_yticklabels(), methods, strict=True):
                    if m == "HIF":
                        tick.set_fontweight("bold")
            ax.set_ylim(-0.6, len(methods) - 0.4)
            ax.set_xlim(0.25, 1.02)
            _axes_style(ax, grid_axis="x")
            if i == 0:
                ax.set_title(CORRUPTIONS[corruption])
            if i == len(frames) - 1:
                ax.set_xlabel("ROC-AUC")
        axes[i, 0].set_ylabel(DATASETS[ds][0], fontweight="bold")
    fig.subplots_adjust(left=0.17, right=0.99, top=0.93, bottom=0.12, wspace=0.08)
    return _save(fig, dest, "detection")


def layer_rejections(out: Path, dest: Path) -> Path | None:
    """One panel per dataset; per generator, the share of its records each
    layer rejects at its own threshold (a record can be rejected by several
    layers, so the bars are side by side, not stacked)."""
    raw = _read(out / "full_benchmark.csv")
    if raw is None or not set(LAYERS) <= set(raw.columns):
        return None
    plt = _pyplot()
    from matplotlib.patches import Patch

    s = seed_summary(raw, ["dataset", "generator"], list(LAYERS), decimals=6)
    datasets = [d for d in DATASETS if d in set(s["dataset"])]
    fig, axes = plt.subplots(
        1, len(datasets), figsize=(FULL_WIDTH, 2.3), sharey=True, squeeze=False
    )
    width = 0.26
    for ax, ds in zip(axes[0], datasets, strict=True):
        part = s[s["dataset"] == ds].set_index("generator")
        gens = [g for g in GENERATORS if g in part.index]
        for k, (layer, color) in enumerate(zip(LAYERS, COLORS, strict=False)):
            x = [g + (k - 1) * width for g in range(len(gens))]
            ax.bar(
                x,
                [part.loc[g, f"{layer}_mean"] for g in gens],
                width=width - 0.03,
                yerr=[part.loc[g, f"{layer}_sem"] for g in gens],
                color=color,
                edgecolor=INK,
                linewidth=0.4,
                error_kw={"elinewidth": 0.6, "ecolor": INK},
                zorder=3,
            )
        ax.axhline(ALPHA, color=MUTED, lw=0.6, ls=(0, (3, 2)), zorder=2)
        ax.set_xticks(range(len(gens)))
        ax.set_xticklabels(
            [SHORT_GENERATORS[g] for g in gens], rotation=45, ha="right", fontsize=7
        )
        ax.set_title(DATASETS[ds][0])
        ax.set_ylim(0, 1.04)
        _axes_style(ax, grid_axis="y")
    axes[0, 0].set_ylabel("Share of records rejected")
    fig.legend(
        handles=[
            Patch(facecolor=c, edgecolor=INK, linewidth=0.4, label=name)
            for c, name in zip(COLORS, LAYERS.values(), strict=False)
        ],
        loc="upper center",
        ncol=3,
        fontsize=7,
        bbox_to_anchor=(0.5, 1.0),
    )
    fig.subplots_adjust(left=0.07, right=0.99, top=0.82, bottom=0.22, wspace=0.08)
    return _save(fig, dest, "layer_rejections")


def dimensionality(out: Path, dest: Path) -> Path | None:
    """Measured false-rejection rate (top) and ROC-AUC averaged over error
    types (bottom) against the number of columns, one line per aggregator."""
    raw = _read(out / "aggregator_dimensionality_credit_raw.csv")
    if raw is None:
        return None
    plt = _pyplot()
    from matplotlib.lines import Line2D

    raw = raw.assign(
        agg=raw["variant"]
        .str.extract(r"\((\w+)\)", expand=False)
        .fillna(raw["variant"])
    )
    frr = seed_summary(
        raw.drop_duplicates(["seed", "width", "agg"]),
        ["width", "agg"],
        ["genuine_frr"],
        decimals=6,
    )
    auc = seed_summary(
        raw[raw["level"] == TOP_LEVEL]
        .groupby(["seed", "width", "agg"], as_index=False)["roc_auc"]
        .mean(),
        ["width", "agg"],
        ["roc_auc"],
        decimals=6,
    )
    fig, (top, bottom) = plt.subplots(2, 1, figsize=(COLUMN_WIDTH, 3.9), sharex=True)
    top.axhline(ALPHA, color=MUTED, lw=0.6, ls=(0, (3, 2)), zorder=1)
    top.text(4.2, ALPHA + 0.001, r"$\alpha$", color=MUTED, fontsize=7, va="bottom")
    widths = sorted(raw["width"].unique())
    offsets = {a: (k - 2) * 0.25 for k, a in enumerate(AGGREGATORS)}
    for (agg, (_, marker)), color in zip(AGGREGATORS.items(), COLORS, strict=True):
        for ax, s, metric in ((top, frr, "genuine_frr"), (bottom, auc, "roc_auc")):
            part = s[s["agg"] == agg].sort_values("width")
            if part.empty:
                continue
            ax.errorbar(
                part["width"] + offsets[agg],
                part[f"{metric}_mean"],
                yerr=part[f"{metric}_sem"],
                color=color,
                marker=marker,
                ms=4,
                mec=INK,
                mew=0.5,
                lw=1.2,
                elinewidth=0.6,
                capsize=0,
                zorder=3,
            )
    top.set_ylabel("False-rejection rate")
    top.set_ylim(0.0, 0.10)
    bottom.set_ylabel("ROC-AUC")
    bottom.set_xlabel("Number of columns")
    bottom.set_xticks(widths)
    for ax in (top, bottom):
        _axes_style(ax)
    fig.legend(
        handles=[
            Line2D(
                [],
                [],
                color=c,
                marker=m,
                ms=4,
                mec=INK,
                mew=0.5,
                lw=1.2,
                label=name,
            )
            for (name, m), c in zip(AGGREGATORS.values(), COLORS, strict=True)
        ],
        loc="upper center",
        ncol=3,
        fontsize=6.5,
        handletextpad=0.3,
        columnspacing=0.9,
        bbox_to_anchor=(0.55, 1.0),
    )
    fig.subplots_adjust(left=0.17, right=0.97, top=0.88, bottom=0.11, hspace=0.12)
    return _save(fig, dest, "dimensionality")


def filtering_effects(out: Path, dest: Path) -> Path | None:
    """Forest plot: per dataset and generator, the change in macro-F1 from
    HIF filtering with its 95% t-interval; filled markers are significant
    after Bonferroni correction."""
    s = _read(out / "multiple_comparisons.csv")
    if s is None:
        return None
    s = s[s["n"] >= 3]
    plt = _pyplot()
    from matplotlib.lines import Line2D

    rows = []
    for ds in DATASETS:
        for gen in GENERATORS:
            hit = s[(s["dataset"] == ds) & (s["generator"] == gen)]
            if len(hit):
                rows.append((ds, gen, hit.iloc[0]))
    if not rows:
        return None
    fig, ax = plt.subplots(figsize=(COLUMN_WIDTH, 0.17 * len(rows) + 0.9))
    ax.axvline(0.0, color=MUTED, lw=0.6, zorder=1)
    labels, previous, y = [], None, 0.0
    positions = []
    for ds, gen, r in rows:
        if previous is not None and ds != previous:
            y += 0.6  # gap between datasets
        positions.append(y)
        significant = bool(r["sig_bonf"])
        ax.errorbar(
            r["delta"],
            -y,
            xerr=[[r["delta"] - r["ci_low"]], [r["ci_high"] - r["delta"]]],
            fmt="o",
            ms=4,
            color=INK,
            mfc=INK if significant else "white",
            mec=INK,
            mew=0.6,
            ecolor=INK,
            elinewidth=0.7,
            capsize=0,
            zorder=3,
        )
        labels.append(GENERATORS[gen])
        previous = ds
        y += 1.0
    ax.set_yticks([-p for p in positions])
    ax.set_yticklabels(labels, fontsize=7)
    # dataset names to the right of their block
    for ds in DATASETS:
        ys = [-p for p, (d, *_rest) in zip(positions, rows, strict=True) if d == ds]
        if ys:
            ax.text(
                1.01,
                (max(ys) + min(ys)) / 2,
                DATASETS[ds][0],
                transform=ax.get_yaxis_transform(),
                rotation=270,
                va="center",
                ha="left",
                fontsize=7,
                color=MUTED,
            )
    ax.set_xlabel(r"$\Delta$ macro-F1 (HIF-filtered $-$ unfiltered)")
    _axes_style(ax, grid_axis="x")
    ax.legend(
        handles=[
            Line2D(
                [],
                [],
                ls="",
                marker="o",
                mfc=INK,
                mec=INK,
                mew=0.6,
                label="significant (Bonferroni)",
            ),
            Line2D(
                [],
                [],
                ls="",
                marker="o",
                mfc="white",
                mec=INK,
                mew=0.6,
                label="not significant",
            ),
        ],
        loc="lower right",
        fontsize=6.5,
        handletextpad=0.2,
    )
    fig.subplots_adjust(left=0.27, right=0.92, top=0.98, bottom=0.14)
    return _save(fig, dest, "filtering_effects")


FIGURES: dict[str, Callable[[Path, Path], Path | None]] = {
    "fidelity_vs_integrity": fidelity_vs_integrity,
    "detection": detection,
    "layer_rejections": layer_rejections,
    "dimensionality": dimensionality,
    "filtering_effects": filtering_effects,
}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--outputs", default="outputs")
    parser.add_argument("--dest", default="outputs/figures")
    args = parser.parse_args()
    out, dest = Path(args.outputs), Path(args.dest)
    for name, make in FIGURES.items():
        path = make(out, dest)
        print(f"{name}: {path if path else 'inputs missing, skipped'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
