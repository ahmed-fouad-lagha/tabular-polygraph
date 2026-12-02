"""Kaggle GPU job: train TabDDPM cohorts prepared by ``scripts/kaggle_tabddpm.py``.

Runs as a private Kaggle script kernel with GPU and internet enabled.  It
installs the locked TabDDPM environment (``requirements-tabddpm-gpu.lock``,
resolved from the same requirements as the local CPU lock, with CUDA torch)
into a virtual environment and calls
the package's own ``_tabddpm_runner.py`` for every job, i.e. the same code
path as local runs.  Results are written to ``/kaggle/working/out``.

This file is copied into the kernel bundle; it uses only the standard library.
"""

from __future__ import annotations

import json
import os
import queue
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

VENV = Path("/tmp/tabddpm-venv")
OUT = Path("/kaggle/working/out")
TORCH_CUDA_INDEX = "https://download.pytorch.org/whl/cu121"
LOCK = "requirements-tabddpm-gpu.lock"
# Jobs are small and overhead-bound, so several share a GPU; a Kaggle GPU
# session has 4 CPU cores, hence 2 jobs per GPU on the 2 x T4 machine.
JOBS_PER_GPU = 2


def sh(*cmd: str, env: dict | None = None) -> str:
    print("$", " ".join(cmd), flush=True)
    proc = subprocess.run(cmd, capture_output=True, text=True, check=False, env=env)
    if proc.returncode != 0:
        print(proc.stdout[-4000:], proc.stderr[-4000:], sep="\n", flush=True)
        raise SystemExit(f"command failed: {cmd[0]} ... ({proc.returncode})")
    return proc.stdout


def find_bundle() -> Path:
    hits = sorted(Path("/kaggle/input").rglob("jobs.json"))
    if not hits:
        raise SystemExit("jobs.json not found under /kaggle/input")
    return hits[0].parent


def build_env(bundle: Path) -> Path:
    sh(sys.executable, "-m", "pip", "install", "-q", "uv")
    sh("uv", "venv", "-q", "-p", "3.11", str(VENV))
    sh(
        "uv",
        "pip",
        "sync",
        "-q",
        "--python",
        str(VENV / "bin" / "python"),
        str(bundle / LOCK),
        "--extra-index-url",
        TORCH_CUDA_INDEX,
        "--index-strategy",
        "unsafe-best-match",
    )
    python = VENV / "bin" / "python"
    print(
        sh(
            str(python),
            "-c",
            "import torch; print('torch', torch.__version__, 'cuda', "
            "torch.cuda.is_available(), torch.cuda.get_device_name(0) "
            "if torch.cuda.is_available() else '')",
        ),
        flush=True,
    )
    return python


def run_job(job: dict, bundle: Path, python: Path, slots: queue.Queue) -> dict:
    """Fit and sample one cohort on a free GPU slot (one CPU thread per job)."""
    gpu = slots.get()
    try:
        return _run_on_gpu(job, bundle, python, gpu)
    finally:
        slots.put(gpu)


def _run_on_gpu(job: dict, bundle: Path, python: Path, gpu: int) -> dict:
    env = {
        **os.environ,
        "CUDA_VISIBLE_DEVICES": str(gpu),
        "OMP_NUM_THREADS": "1",
        "MKL_NUM_THREADS": "1",
    }
    runner = bundle / "_tabddpm_runner.py"
    model = Path("/tmp") / f"{job['id']}.pkl"
    out = OUT / job["cache_name"]
    t0 = time.time()
    sh(
        str(python),
        str(runner),
        "fit",
        str(bundle / "jobs" / f"{job['id']}.parquet"),
        str(model),
        *job["fit_args"],
        env=env,
    )
    t_fit = time.time() - t0
    sh(
        str(python),
        str(runner),
        "sample",
        str(model),
        str(out),
        "--n",
        str(job["n"]),
        "--seed",
        str(job["seed"]),
        env=env,
    )
    model.unlink(missing_ok=True)
    return {
        "id": job["id"],
        "gpu": gpu,
        "fit_seconds": round(t_fit, 1),
        "total_seconds": round(time.time() - t0, 1),
    }


def gpu_count() -> int:
    out = subprocess.run(
        ["nvidia-smi", "--list-gpus"], capture_output=True, text=True, check=False
    )
    return max(1, len([line for line in out.stdout.splitlines() if line.strip()]))


def main() -> None:
    bundle = find_bundle()
    jobs = json.loads((bundle / "jobs.json").read_text())
    python = build_env(bundle)
    OUT.mkdir(parents=True, exist_ok=True)
    todo = [j for j in jobs if not (OUT / j["cache_name"]).exists()]
    n_gpus = gpu_count()
    workers = min(len(todo), n_gpus * JOBS_PER_GPU) or 1
    slots: queue.Queue = queue.Queue()
    for i in range(workers):
        slots.put(i % n_gpus)
    print(f"{len(todo)} job(s) on {n_gpus} GPU(s), {workers} at a time", flush=True)

    timings: list[dict] = []
    failures: list[str] = []
    with ThreadPoolExecutor(max_workers=workers) as pool:
        futures = {
            pool.submit(run_job, job, bundle, python, slots): job for job in todo
        }
        for done, fut in enumerate(as_completed(futures), 1):
            job = futures[fut]
            try:
                timings.append(fut.result())
                print(f"[{done}/{len(todo)}] {timings[-1]}", flush=True)
            except SystemExit as exc:  # sh() failure; keep the other jobs going
                failures.append(job["id"])
                print(f"[{done}/{len(todo)}] FAILED {job['id']}: {exc}", flush=True)
            (OUT / "timings.json").write_text(json.dumps(timings, indent=1))
    if failures:
        (OUT / "failures.json").write_text(json.dumps(failures, indent=1))
        raise SystemExit(f"{len(failures)} job(s) failed: {failures}")


if __name__ == "__main__":
    main()
