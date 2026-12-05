"""
Figures of the results, from the files in ``outputs/``.

* ``fidelity_vs_integrity.pdf``: per generator and dataset, the mean KS
  complement of the synthetic cohort (script 03) against its HIF pass rate,
  with the pass-rate range of held-out real records (script 14) as reference.

Run:
    python scripts/make_figures.py [--outputs outputs] [--dest outputs/figures]
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import pandas as pd

GENERATORS = {
    "gaussian": "Gaussian copula",
    "vine": "Vine copula",
    "ctgan": "CTGAN",
    "tvae": "TVAE",
    "tabddpm": "TabDDPM",
}
# categorical slots in fixed order (colour-blind checked); the dataset is also
# encoded by the marker shape, so identity never rests on colour alone
COLORS = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac"]
DATASETS = {
    "census_acs": ("Census ACS", "o"),
    "adult": ("Adult", "s"),
    "credit": ("Credit", "D"),
    "online_purchases": ("Online Purchases", "^"),
    "supermarket_sales": ("Supermarket Sales", "v"),
}


def fidelity_vs_integrity(out: Path, dest: Path) -> Path | None:
    bench = out / "full_benchmark.csv"
    if not bench.exists():
        return None
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D

    s = (
        pd.read_csv(bench)
        .groupby(["dataset", "generator"], as_index=False)[
            ["ks_complement", "hif_score"]
        ]
        .mean()
    )
    plt.rcParams.update(
        {
            "font.size": 8,
            "axes.edgecolor": "#666666",
            "axes.labelcolor": "#191919",
            "xtick.color": "#666666",
            "ytick.color": "#666666",
            "pdf.fonttype": 42,
        }
    )
    fig, ax = plt.subplots(figsize=(3.35, 2.9))

    real = out / "real_data_reference.csv"
    if real.exists():
        r = pd.read_csv(real)
        held = r.loc[r["split"] == "held_out", "hif_score_mean"]
        ax.axhspan(held.min(), held.max(), color="#d9d9d9", lw=0, zorder=0)
        ax.text(
            0.705,
            held.min() - 0.015,
            "real records (held out)",
            color="#666666",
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
                edgecolor="#191919",
                linewidth=0.6,
                zorder=3,
            )

    ax.set_xlabel("KS complement (marginal fidelity)")
    ax.set_ylabel("HIF pass rate")
    ax.set_xlim(0.70, 1.00)
    ax.set_ylim(-0.03, 1.03)
    ax.grid(color="#eeeeee", lw=0.5, zorder=0)
    ax.spines[["top", "right"]].set_visible(False)

    gen_handles = [
        Line2D(
            [],
            [],
            ls="",
            marker="o",
            color=c,
            markeredgecolor="#191919",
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
            markeredgecolor="#191919",
            markeredgewidth=0.6,
            label=name,
        )
        for name, m in DATASETS.values()
    ]
    fig.legend(
        handles=gen_handles + ds_handles,
        loc="lower center",
        ncol=2,
        frameon=False,
        fontsize=6.5,
        handletextpad=0.2,
        columnspacing=1.0,
        bbox_to_anchor=(0.55, 0.0),
    )
    fig.subplots_adjust(left=0.14, right=0.95, top=0.98, bottom=0.42)

    dest.mkdir(parents=True, exist_ok=True)
    path = dest / "fidelity_vs_integrity.pdf"
    fig.savefig(path)
    fig.savefig(path.with_suffix(".png"), dpi=200)
    plt.close(fig)
    return path


FIGURES = {"fidelity_vs_integrity": fidelity_vs_integrity}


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
