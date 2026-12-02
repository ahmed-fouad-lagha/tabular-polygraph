"""Train TabDDPM cohorts on a Kaggle GPU and place them in the synthetic cache.

Kaggle is only an accelerator: ``prepare`` builds exactly the training frames
the benchmark uses (``benchmark_cohort``) and a copy of this package, ``push``
uploads them as a private dataset and starts a private GPU kernel that runs
``TabDDPMGenerator`` from that copy (the same code as local runs), and
``pull`` writes the samples into ``SYNTH_CACHE_DIR`` under the names
``generate()`` looks up, with the remote torch/CUDA/GPU in their metadata.
Any cohort that is missing is simply trained locally by the experiment script.

Usage:
    python scripts/kaggle_tabddpm.py prepare --seeds 5
    python scripts/kaggle_tabddpm.py push
    python scripts/kaggle_tabddpm.py status
    python scripts/kaggle_tabddpm.py pull

``compare`` trains candidate configurations (``CANDIDATES``) on one seed;
``pull`` reports their diagnostics and caches nothing.

``pull`` also reports, per cohort, convergence diagnostics (share of values
at the real min/max, mean KS) and writes them to ``<bundle>/diagnostics.csv``.
A quick check of the configuration on a few datasets before a full batch is
just a small ``prepare``, e.g. ``prepare --datasets adult --seeds 1``; its
cohorts are kept and reused by the full batch.

Requires the Kaggle CLI with an API token (``kaggle config view``).
"""

from __future__ import annotations

import argparse
import json
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import ks_2samp

SCRIPTS = Path(__file__).resolve().parent
ROOT = SCRIPTS.parent
sys.path.insert(0, str(SCRIPTS))
sys.path.insert(0, str(ROOT))

# ruff: noqa: E402
from _exp_utils import (
    BENCHMARK_DATASETS,
    GENERATOR_SETTINGS,
    N_SEEDS_PAIRED,
    SYNTH_CACHE_DIR,
    _atomic_write,
    benchmark_cohort,
    cohort_cache_path,
    cohort_recipe,
    write_cohort_metadata,
)
from tabular_polygraph.generators import TabDDPMGenerator

DEFAULT_BUNDLE = ROOT / "data" / "kaggle_tabddpm"
# What ``pip install`` needs to build the package (tracked files only).
PACKAGE_FILES = (
    "tabular_polygraph",
    "pyproject.toml",
    "README.md",
    "LICENSE",
    "LICENSE-Apache-2.0",
    "NOTICE",
)
DATASET_SLUG = "tabular-polygraph-tabddpm-jobs"
KERNEL_SLUG = "tabular-polygraph-tabddpm"
# Candidate TabDDPM configurations for ``compare``: overrides on top of
# GENERATOR_SETTINGS["tabddpm"].  Chosen by convergence diagnostics only,
# never by HIF.  Weight decay 0 and T = 100 follow the original TabDDPM
# implementation's tuned configurations for small datasets.
CANDIDATES: dict[str, dict] = {
    "settings": {},
    "wd0": {"weight_decay": 0.0},
    "wd0_T100": {"weight_decay": 0.0, "num_timesteps": 100},
    "wd0_lr3e-4": {"weight_decay": 0.0, "lr": 3e-4},
}


def _kaggle(*args: str) -> str:
    proc = subprocess.run(
        ["kaggle", *args], capture_output=True, text=True, check=False
    )
    if proc.returncode != 0:
        raise SystemExit(f"kaggle {' '.join(args)} failed:\n{proc.stderr}")
    return proc.stdout


def _username() -> str:
    for line in _kaggle("config", "view").splitlines():
        if line.strip().startswith("- username:"):
            return line.split(":", 1)[1].strip()
    raise SystemExit("Could not determine the Kaggle username (kaggle config view)")


def _new_bundle(bundle: Path) -> Path:
    if bundle.exists():
        shutil.rmtree(bundle)
    data_dir = bundle / "dataset"
    (data_dir / "jobs").mkdir(parents=True)
    return data_dir


def _job(
    job_id: str,
    cache_name: str,
    train: pd.DataFrame,
    n: int,
    seed: int,
    data_dir: Path,
    **meta,
) -> dict:
    """Write the training frame and return the job record."""
    train.to_parquet(data_dir / "jobs" / f"{job_id}.parquet", index=False)
    kwargs = dict(meta.pop("generator_kwargs"))
    TabDDPMGenerator(seed=seed, **kwargs)  # reject invalid settings before upload
    return {
        "id": job_id,
        "cache_name": cache_name,
        "seed": seed,
        "n": n,
        "generator_kwargs": kwargs,
        **meta,
    }


def compare(args: argparse.Namespace) -> None:
    """Candidate configurations (CANDIDATES) on seed ``args.seed`` of each
    dataset's benchmark frame; ``pull`` reports their diagnostics only."""
    data_dir = _new_bundle(args.bundle)
    jobs = []
    for dataset in args.datasets:
        train, _, n = benchmark_cohort(dataset, args.rows, args.seed)
        for name in args.variants or CANDIDATES:
            kwargs = {**GENERATOR_SETTINGS["tabddpm"], **CANDIDATES[name]}
            job_id = f"compare_{dataset}_{name}"
            jobs.append(
                _job(
                    job_id,
                    f"{job_id}.parquet",
                    train,
                    n,
                    args.seed,
                    data_dir,
                    dataset=dataset,
                    variant=name,
                    generator_kwargs=kwargs,
                )
            )
    _write_bundle(args.bundle, jobs)
    print(f"Prepared {len(jobs)} candidate job(s) in {args.bundle}")


def prepare(args: argparse.Namespace) -> None:
    bundle: Path = args.bundle
    data_dir = _new_bundle(bundle)
    settings = GENERATOR_SETTINGS["tabddpm"]

    # Exactly the frames the benchmark (script 03) fits its generators on.
    jobs = []
    for dataset in args.datasets or BENCHMARK_DATASETS:
        for seed in range(42, 42 + args.seeds):
            train, _, n = benchmark_cohort(dataset, args.rows, seed)
            cache_path = cohort_cache_path(train, n, seed, "tabddpm")
            if cache_path.exists():
                continue
            jobs.append(
                _job(
                    cache_path.stem,
                    cache_path.name,
                    train,
                    n,
                    seed,
                    data_dir,
                    dataset=dataset,
                    generator_kwargs=dict(settings),
                )
            )
    _write_bundle(bundle, jobs)
    print(f"Prepared {len(jobs)} TabDDPM job(s) in {bundle}")


def _write_bundle(bundle: Path, jobs: list[dict]) -> None:
    data_dir = bundle / "dataset"
    (data_dir / "jobs.json").write_text(json.dumps(jobs, indent=1))
    # The kernel installs this checkout's package from its tracked source
    # files.  Plain files, not a wheel: Kaggle unpacks archives (a wheel is a
    # zip) when it mounts a dataset.
    package_dir = data_dir / "package"
    tracked = subprocess.run(
        ["git", "ls-files", *PACKAGE_FILES],
        cwd=ROOT,
        check=True,
        capture_output=True,
        text=True,
    ).stdout.split()
    for rel in tracked:
        target = package_dir / rel
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy(ROOT / rel, target)

    user = _username()
    (data_dir / "dataset-metadata.json").write_text(
        json.dumps(
            {
                "title": DATASET_SLUG,
                "id": f"{user}/{DATASET_SLUG}",
                "licenses": [{"name": "CC0-1.0"}],
            },
            indent=1,
        )
    )
    kernel_dir = bundle / "kernel"
    kernel_dir.mkdir()
    shutil.copy(SCRIPTS / "kaggle" / "tabddpm_kernel.py", kernel_dir)
    (kernel_dir / "kernel-metadata.json").write_text(
        json.dumps(
            {
                "id": f"{user}/{KERNEL_SLUG}",
                "title": KERNEL_SLUG,
                "code_file": "tabddpm_kernel.py",
                "language": "python",
                "kernel_type": "script",
                "is_private": True,
                "enable_gpu": True,
                "enable_internet": True,
                "dataset_sources": [f"{user}/{DATASET_SLUG}"],
                "competition_sources": [],
                "kernel_sources": [],
            },
            indent=1,
        )
    )


def _wait_for_dataset(ref: str, timeout_s: int = 900) -> None:
    import time

    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        # Right after creation the status endpoint can answer 403 until the
        # dataset is registered; treat errors as "not ready yet".
        proc = subprocess.run(
            ["kaggle", "datasets", "status", ref],
            capture_output=True,
            text=True,
            check=False,
        )
        state = proc.stdout.strip().lower() if proc.returncode == 0 else "pending"
        if state == "ready":
            return
        if state in ("error", "failed"):
            raise SystemExit(f"Kaggle dataset {ref} failed to process: {state}")
        time.sleep(15)
    raise SystemExit(f"Kaggle dataset {ref} not ready after {timeout_s}s")


def push(args: argparse.Namespace) -> None:
    data_dir, kernel_dir = args.bundle / "dataset", args.bundle / "kernel"
    ref = json.loads((data_dir / "dataset-metadata.json").read_text())["id"]
    exists = subprocess.run(
        ["kaggle", "datasets", "status", ref],
        capture_output=True,
        text=True,
        check=False,
    )
    if exists.returncode == 0:
        cmd = ["datasets", "version", "-m", "update jobs"]
    else:
        cmd = ["datasets", "create"]
    print(_kaggle(*cmd, "-p", str(data_dir), "--dir-mode", "zip"))
    print(f"Waiting for Kaggle to process {ref} ...", flush=True)
    _wait_for_dataset(ref)
    print(_kaggle("kernels", "push", "-p", str(kernel_dir)))


def status(args: argparse.Namespace) -> None:
    print(_kaggle("kernels", "status", f"{_username()}/{KERNEL_SLUG}"))


def pull(args: argparse.Namespace) -> None:
    data_dir, out_dir = args.bundle / "dataset", args.bundle / "output"
    if out_dir.exists():
        shutil.rmtree(out_dir)
    out_dir.mkdir(parents=True)
    _kaggle("kernels", "output", f"{_username()}/{KERNEL_SLUG}", "-p", str(out_dir))
    jobs = json.loads((data_dir / "jobs.json").read_text())
    SYNTH_CACHE_DIR.mkdir(parents=True, exist_ok=True)
    placed, diagnostics = 0, []
    for job in jobs:
        hits = list(out_dir.rglob(job["cache_name"]))
        if not hits:
            print(f"missing: {job['id']}")
            continue
        train = pd.read_parquet(data_dir / "jobs" / f"{job['id']}.parquet")
        syn = pd.read_parquet(hits[0])
        if syn.columns.tolist() != train.columns.tolist() or len(syn) != job["n"]:
            raise SystemExit(f"{job['id']}: sample does not match its training frame")
        fit = json.loads(Path(f"{hits[0]}.fit.json").read_text())
        diagnostics.append(
            {
                "dataset": job["dataset"],
                "variant": job.get("variant", "settings"),
                "seed": job["seed"],
                "n_train": len(train),
                **convergence_diagnostics(train, syn),
                "fit_minutes": round(fit["fit_seconds"] / 60, 1),
            }
        )
        if "variant" in job:  # a candidate configuration: report, never cache
            continue
        expected = cohort_cache_path(train, job["n"], job["seed"], "tabddpm")
        if expected.name != job["cache_name"]:
            raise SystemExit(
                f"{job['id']}: the cohort recipe changed since 'prepare' "
                "(generator code, settings or library pins); prepare and run again."
            )
        target = SYNTH_CACHE_DIR / job["cache_name"]
        _atomic_write(target, lambda p, s=syn: s.to_parquet(p, index=False))
        write_cohort_metadata(
            target,
            job["seed"],
            job["n"],
            cohort_recipe("tabddpm", None),
            device="kaggle-gpu",
            remote=fit,
        )
        loss = Path(f"{hits[0]}.loss.csv")
        if loss.exists():
            _atomic_write(
                target.with_suffix(".loss.csv"),
                lambda p, src=loss: shutil.copyfile(src, p),
            )
        placed += 1
    print(f"Placed {placed}/{len(jobs)} cohort(s) in {SYNTH_CACHE_DIR}")
    if diagnostics:
        table = pd.DataFrame(diagnostics)
        table.to_csv(args.bundle / "diagnostics.csv", index=False)
        print(table.to_string(index=False))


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


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--bundle", type=Path, default=DEFAULT_BUNDLE)
    sub = ap.add_subparsers(dest="command", required=True)
    p = sub.add_parser("prepare", help="build training frames and job list")
    # The benchmark (script 03) uses the most seeds of any TabDDPM consumer.
    p.add_argument("--seeds", type=int, default=N_SEEDS_PAIRED)
    p.add_argument("--rows", type=int, default=2000)
    p.add_argument("--datasets", nargs="*", help="default: all benchmarks")
    p.set_defaults(func=prepare)
    c = sub.add_parser("compare", help="candidate configurations (no caching)")
    c.add_argument("--datasets", nargs="+", required=True)
    c.add_argument("--variants", nargs="*", choices=list(CANDIDATES))
    c.add_argument("--rows", type=int, default=2000)
    c.add_argument("--seed", type=int, default=42)
    c.set_defaults(func=compare)
    sub.add_parser("push", help="upload dataset and start kernel").set_defaults(
        func=push
    )
    sub.add_parser("status", help="kernel status").set_defaults(func=status)
    sub.add_parser("pull", help="download results into the cache").set_defaults(
        func=pull
    )
    args = ap.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
