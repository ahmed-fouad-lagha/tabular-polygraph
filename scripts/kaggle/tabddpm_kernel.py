"""Kaggle GPU job: train TabDDPM cohorts prepared by ``scripts/kaggle_tabddpm.py``.

Runs as a private Kaggle script kernel with GPU and internet enabled.  It
installs the bundled source of ``tabular_polygraph`` (core dependencies only;
Kaggle's own CUDA build of torch is used) and runs every job through
``TabDDPMGenerator.fit`` / ``generate``, i.e. the same code path as local runs.
Each job runs in a child process pinned to one GPU.  Results go to
``/kaggle/working/out``: the sample (``<cache_name>``), its loss trace
(``<cache_name>.loss.csv``) and the fit report with the remote environment
(``<cache_name>.fit.json``).

The parent process uses only the standard library.
"""

from __future__ import annotations

import json
import os
import queue
import shutil
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

OUT = Path("/kaggle/working/out")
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


def install(bundle: Path) -> None:
    """pip-install the bundled package source (copied out of the read-only
    input mount, since building writes next to the sources)."""
    source = bundle / "package"
    if not (source / "pyproject.toml").exists():
        listing = sorted(str(p.relative_to(bundle)) for p in bundle.rglob("*"))[:50]
        raise SystemExit(f"package source missing from the bundle: {listing}")
    build = Path("/tmp/tabular_polygraph_src")
    shutil.rmtree(build, ignore_errors=True)
    shutil.copytree(source, build)
    # The mount is read-only and copytree keeps modes; the build writes here.
    for path in [build, *build.rglob("*")]:
        path.chmod(path.stat().st_mode | 0o200)
    sh(sys.executable, "-m", "pip", "install", "-q", str(build))
    print(sh(sys.executable, __file__, "--env"), flush=True)


def environment() -> dict:
    import numpy
    import sklearn
    import torch

    return {
        "torch": torch.__version__,
        "cuda": torch.version.cuda,
        "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
        "numpy": numpy.__version__,
        "scikit-learn": sklearn.__version__,
    }


def child(job_path: str, bundle: str) -> None:
    """Fit and sample one job (runs in a process pinned to one GPU)."""
    import pandas as pd

    from tabular_polygraph.generators import TabDDPMGenerator

    job = json.loads(Path(job_path).read_text())
    train = pd.read_parquet(Path(bundle) / "jobs" / f"{job['id']}.parquet")
    gen = TabDDPMGenerator(seed=job["seed"], **job["generator_kwargs"]).fit(train)
    syn = gen.generate(job["n"], seed=job["seed"]).drop(columns="syn_id")
    out = OUT / job["cache_name"]
    syn.to_parquet(out, index=False)
    gen.loss_values.to_csv(f"{out}.loss.csv", index=False)
    Path(f"{out}.fit.json").write_text(
        json.dumps({**gen.fit_info, "environment": environment()}, indent=1)
    )


def run_job(job: dict, bundle: Path, slots: queue.Queue) -> dict:
    gpu = slots.get()
    try:
        env = {
            **os.environ,
            "CUDA_VISIBLE_DEVICES": str(gpu),
            "OMP_NUM_THREADS": "1",
            "MKL_NUM_THREADS": "1",
        }
        job_path = Path("/tmp") / f"{job['id']}.json"
        job_path.write_text(json.dumps(job))
        t0 = time.time()
        sh(sys.executable, __file__, "--job", str(job_path), str(bundle), env=env)
        return {"id": job["id"], "gpu": gpu, "seconds": round(time.time() - t0, 1)}
    finally:
        slots.put(gpu)


def gpu_count() -> int:
    out = subprocess.run(
        ["nvidia-smi", "--list-gpus"], capture_output=True, text=True, check=False
    )
    return max(1, len([line for line in out.stdout.splitlines() if line.strip()]))


def main() -> None:
    bundle = find_bundle()
    jobs = json.loads((bundle / "jobs.json").read_text())
    install(bundle)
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
        futures = {pool.submit(run_job, job, bundle, slots): job for job in todo}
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
    if sys.argv[1:2] == ["--job"]:
        child(sys.argv[2], sys.argv[3])
    elif sys.argv[1:2] == ["--env"]:
        print(json.dumps(environment()))
    else:
        main()
