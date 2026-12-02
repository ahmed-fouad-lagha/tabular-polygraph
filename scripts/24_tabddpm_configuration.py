"""
Experiment: choosing the TabDDPM configuration by convergence diagnostics.

Each candidate (``TABDDPM_CANDIDATES``: overrides on top of
``GENERATOR_SETTINGS["tabddpm"]``) is trained on one seed's benchmark training
frame of each dataset (``benchmark_cohort``) and samples as many rows; the
diagnostics are the share of continuous synthetic values at the real min/max
(an undertrained TabDDPM diverges and its values are clipped there) next to
the real share, and the mean KS distance (``convergence_diagnostics``).  The
choice uses these diagnostics only, never HIF.  Runs on a GPU when torch
sees one.

Run:
    python scripts/24_tabddpm_configuration.py --datasets adult credit census_acs
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))

# ruff: noqa: E402
from _exp_utils import (
    GENERATOR_SETTINGS,
    TABDDPM_CANDIDATES,
    benchmark_cohort,
    convergence_diagnostics,
)
from tabular_polygraph.generators import TabDDPMGenerator


def run_candidate(dataset: str, candidate: str, seed: int, n_rows: int) -> dict:
    train, _, n = benchmark_cohort(dataset, n_rows, seed)
    kwargs = {**GENERATOR_SETTINGS["tabddpm"], **TABDDPM_CANDIDATES[candidate]}
    gen = TabDDPMGenerator(seed=seed, **kwargs).fit(train)
    syn = gen.generate(n, seed=seed).drop(columns="syn_id")
    return {
        "dataset": dataset,
        "candidate": candidate,
        "seed": seed,
        **TABDDPM_CANDIDATES[candidate],
        **convergence_diagnostics(train, syn),
        "fit_minutes": round(gen.fit_seconds / 60, 1),
        "device": gen.fit_info["device"],
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[1])
    parser.add_argument(
        "--datasets", nargs="+", default=["adult", "credit", "census_acs"]
    )
    parser.add_argument("--candidates", nargs="+", default=list(TABDDPM_CANDIDATES))
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--rows", type=int, default=2000)
    parser.add_argument("--output-dir", default="outputs")
    args = parser.parse_args()

    out = Path(args.output_dir) / "tabddpm_configuration.csv"
    out.parent.mkdir(parents=True, exist_ok=True)
    done = pd.read_csv(out) if out.exists() else pd.DataFrame()
    rows = done.to_dict("records")
    finished = {(r["dataset"], r["candidate"], r["seed"]) for r in rows}
    for dataset in args.datasets:
        for candidate in args.candidates:
            if (dataset, candidate, args.seed) in finished:
                continue
            rows.append(run_candidate(dataset, candidate, args.seed, args.rows))
            pd.DataFrame(rows).to_csv(out, index=False)  # checkpoint
            print(rows[-1], flush=True)
    print(pd.DataFrame(rows).to_string(index=False))


if __name__ == "__main__":
    main()
