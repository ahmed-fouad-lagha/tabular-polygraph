"""Train TabDDPM cohorts on a Kaggle GPU and place them in the synthetic cache.

Kaggle is only an accelerator: ``prepare`` builds exactly the training frames
the experiment scripts use (``full_cohort`` / ``utility_cohort``), ``push``
uploads them as a private dataset and starts a private GPU kernel running the
package's own ``_tabddpm_runner.py``, and ``pull`` writes the samples into
``SYNTH_CACHE_DIR`` under the names ``generate()`` looks up.  Any cohort that
is missing or mismatched is simply trained locally by the experiment script.

Usage:
    python scripts/kaggle_tabddpm.py prepare --seeds 5
    python scripts/kaggle_tabddpm.py push
    python scripts/kaggle_tabddpm.py status
    python scripts/kaggle_tabddpm.py pull

``probe`` instead prepares a convergence check of candidate TabDDPM
configurations (``PROBE_VARIANTS``) on one cohort; ``pull`` then reports
per-variant diagnostics instead of filling the cache.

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
    SYNTH_CACHE_DIR,
    UTILITY_TARGETS,
    _atomic_write,
    cohort_cache_path,
    cohort_recipe,
    full_cohort,
    generator_epochs,
    tabddpm_epochs,
    utility_cohort,
    write_cohort_metadata,
)
from tabular_polygraph.generators import TabDDPMGenerator

DEFAULT_BUNDLE = ROOT / "data" / "kaggle_tabddpm"
DATASET_SLUG = "tabular-polygraph-tabddpm-jobs"
KERNEL_SLUG = "tabular-polygraph-tabddpm"
PROTOCOLS = ("full", "utility")
# Candidate configurations for ``probe`` (TabDDPMGenerator keyword arguments
# and a gradient-step budget).  B/C follow the original TabDDPM paper's tuned
# setup for the UCI credit "default" data (wide MLP, 30k steps).
PROBE_VARIANTS: dict[str, dict] = {
    "A_synthcity_net": {"steps": 30_000},
    "B_wide_lr1e-3": {
        "steps": 30_000,
        "hidden_layers": 4,
        "hidden_units": 1024,
        "lr": 1e-3,
    },
    "C_wide_lr4.7e-4": {
        "steps": 30_000,
        "hidden_layers": 4,
        "hidden_units": 1024,
        "lr": 4.7e-4,
    },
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


def _training_frame(protocol: str, dataset: str, rows: int, seed: int):
    if protocol == "full":
        real = full_cohort(dataset, rows, seed)
        return real, len(real)
    target, _ = UTILITY_TARGETS[dataset]
    train, _, n_synthetic = utility_cohort(dataset, target, rows, seed)
    return train, n_synthetic


def _protocol_datasets(protocol: str) -> tuple[str, ...]:
    """All benchmarks are audited; utility splits only where there is a target."""
    if protocol == "full":
        return BENCHMARK_DATASETS
    return tuple(UTILITY_TARGETS)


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
    """Write the training frame and return the job record (shared fit args)."""
    train.to_parquet(data_dir / "jobs" / f"{job_id}.parquet", index=False)
    kwargs = dict(meta.pop("generator_kwargs"))
    gen = TabDDPMGenerator(seed=seed, **kwargs)
    return {
        "id": job_id,
        "cache_name": cache_name,
        "seed": seed,
        "n": n,
        "fit_args": gen.fit_args(),
        **meta,
    }


def prepare(args: argparse.Namespace) -> None:
    bundle: Path = args.bundle
    data_dir = _new_bundle(bundle)
    settings = GENERATOR_SETTINGS["tabddpm"]
    datasets = set(args.datasets) if args.datasets else None

    jobs, train_frames = [], {}
    for protocol in args.protocols:
        for dataset in _protocol_datasets(protocol):
            if datasets and dataset not in datasets:
                continue
            for seed in range(42, 42 + args.seeds):
                train, n = _training_frame(protocol, dataset, args.rows, seed)
                cache_path = cohort_cache_path(train, n, seed, "tabddpm")
                job_id = cache_path.stem
                if cache_path.exists() or job_id in train_frames:
                    continue
                train_frames[job_id] = train
                epochs = generator_epochs("tabddpm", len(train))
                jobs.append(
                    _job(
                        job_id,
                        cache_path.name,
                        train,
                        n,
                        seed,
                        data_dir,
                        protocol=protocol,
                        dataset=dataset,
                        generator_kwargs={"epochs": epochs, **settings},
                    )
                )
    _write_bundle(bundle, jobs)
    print(f"Prepared {len(jobs)} TabDDPM job(s) in {bundle}")


def probe(args: argparse.Namespace) -> None:
    """Convergence check of PROBE_VARIANTS on one full cohort."""
    bundle: Path = args.bundle
    data_dir = _new_bundle(bundle)
    dataset = args.dataset
    train = full_cohort(dataset, args.rows, args.seed)
    jobs = []
    for name, spec in PROBE_VARIANTS.items():
        spec = dict(spec)
        steps = spec.pop("steps")
        kwargs = {
            **GENERATOR_SETTINGS["tabddpm"],
            "epochs": tabddpm_epochs(len(train), steps),
            **spec,
        }
        jobs.append(
            _job(
                f"probe_{name}",
                f"probe_{name}.parquet",
                train,
                len(train),
                args.seed,
                data_dir,
                protocol="probe",
                dataset=dataset,
                variant=name,
                steps=steps,
                generator_kwargs=kwargs,
            )
        )
    _write_bundle(bundle, jobs)
    print(f"Prepared {len(jobs)} probe job(s) on {dataset} in {bundle}")


def _write_bundle(bundle: Path, jobs: list[dict]) -> None:
    data_dir = bundle / "dataset"
    (data_dir / "jobs.json").write_text(json.dumps(jobs, indent=1))
    shutil.copy(
        ROOT / "tabular_polygraph" / "generators" / "_tabddpm_runner.py", data_dir
    )
    shutil.copy(ROOT / "requirements-tabddpm-gpu.lock", data_dir)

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
    timings = list(out_dir.rglob("timings.json"))
    if timings:
        shutil.copy(timings[0], args.bundle / "timings.json")
    if jobs and jobs[0]["protocol"] == "probe":
        _report_probe(jobs, data_dir, out_dir)
        return
    SYNTH_CACHE_DIR.mkdir(parents=True, exist_ok=True)

    placed = 0
    for job in jobs:
        hits = list(out_dir.rglob(job["cache_name"]))
        if not hits:
            print(f"missing: {job['id']}")
            continue
        train = pd.read_parquet(data_dir / "jobs" / f"{job['id']}.parquet")
        expected = cohort_cache_path(train, job["n"], job["seed"], "tabddpm")
        if expected.name != job["cache_name"]:
            raise SystemExit(
                f"{job['id']}: the cohort recipe changed since 'prepare' "
                "(generator code, settings or library pins); prepare and run again."
            )
        syn = _restore(job, data_dir, hits[0])
        target = SYNTH_CACHE_DIR / job["cache_name"]
        _atomic_write(target, lambda p, s=syn: s.to_parquet(p, index=False))
        write_cohort_metadata(
            target,
            job["seed"],
            job["n"],
            cohort_recipe("tabddpm", generator_epochs("tabddpm", len(train))),
            device="kaggle-gpu",
        )
        loss = Path(f"{hits[0]}.loss.csv")
        if loss.exists():
            _atomic_write(
                target.with_suffix(".loss.csv"),
                lambda p, src=loss: shutil.copyfile(src, p),
            )
        placed += 1
    print(f"Placed {placed}/{len(jobs)} cohort(s) in {SYNTH_CACHE_DIR}")


def _restore(job: dict, data_dir: Path, sample_path: Path) -> pd.DataFrame:
    train = pd.read_parquet(data_dir / "jobs" / f"{job['id']}.parquet")
    gen = TabDDPMGenerator()
    gen._record_schema(train)
    return gen.restore_schema(pd.read_parquet(sample_path))


def _report_probe(jobs: list[dict], data_dir: Path, out_dir: Path) -> None:
    """Share of synthetic values clipped to the real min/max, and mean KS."""
    timings = {}
    for t in out_dir.rglob("timings.json"):
        timings = {r["id"]: r for r in json.loads(t.read_text())}
    rows = []
    for job in jobs:
        hits = list(out_dir.rglob(job["cache_name"]))
        if not hits:
            rows.append({"variant": job["variant"], "status": "missing"})
            continue
        real = pd.read_parquet(data_dir / "jobs" / f"{job['id']}.parquet")
        syn = _restore(job, data_dir, hits[0])
        num = [
            c
            for c in real.columns
            if pd.api.types.is_numeric_dtype(real[c]) and real[c].nunique() > 20
        ]
        at_bounds = np.mean(
            [
                ((syn[c] >= real[c].max()) | (syn[c] <= real[c].min())).mean()
                for c in num
            ]
        )
        real_bounds = np.mean(
            [
                ((real[c] >= real[c].max()) | (real[c] <= real[c].min())).mean()
                for c in num
            ]
        )
        ks = np.mean([ks_2samp(real[c], syn[c]).statistic for c in num])
        rows.append(
            {
                "variant": job["variant"],
                "steps": job["steps"],
                "share_at_min_or_max": round(float(at_bounds), 4),
                "real_share_at_min_or_max": round(float(real_bounds), 4),
                "mean_ks": round(float(ks), 4),
                "fit_minutes": round(
                    timings.get(job["id"], {}).get("fit_seconds", float("nan")) / 60,
                    1,
                ),
            }
        )
    print(pd.DataFrame(rows).to_string(index=False))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--bundle", type=Path, default=DEFAULT_BUNDLE)
    sub = ap.add_subparsers(dest="command", required=True)
    p = sub.add_parser("prepare", help="build training frames and job list")
    p.add_argument("--seeds", type=int, default=5)
    p.add_argument("--rows", type=int, default=2000)
    p.add_argument("--datasets", nargs="*", help="default: all benchmarks")
    p.add_argument("--protocols", nargs="*", default=list(PROTOCOLS))
    p.set_defaults(func=prepare)
    pr = sub.add_parser("probe", help="prepare a convergence check of variants")
    pr.add_argument("--dataset", default="credit")
    pr.add_argument("--rows", type=int, default=2000)
    pr.add_argument("--seed", type=int, default=42)
    pr.set_defaults(func=probe)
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
