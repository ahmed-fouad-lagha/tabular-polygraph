"""Kaggle GPU job: train TabDDPM cohorts prepared by ``scripts/kaggle_tabddpm.py``.

Runs as a private Kaggle script kernel with GPU and internet enabled.  It
recreates the locked TabDDPM environment (``requirements-tabddpm.lock``, with
the CUDA build of the same torch version) in a virtual environment and calls
the package's own ``_tabddpm_runner.py`` for every job, i.e. the same code
path as local runs.  Results are written to ``/kaggle/working/out``.

This file is copied into the kernel bundle; it uses only the standard library.
"""

from __future__ import annotations

import json
import subprocess
import sys
import time
from pathlib import Path

VENV = Path("/tmp/tabddpm-venv")
OUT = Path("/kaggle/working/out")
TORCH_CUDA_INDEX = "https://download.pytorch.org/whl/cu121"


def sh(*cmd: str) -> str:
    print("$", " ".join(cmd), flush=True)
    proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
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
    lock = (bundle / "requirements-tabddpm.lock").read_text().splitlines()
    gpu_lock = Path("/tmp/requirements-gpu.lock")
    # Same pinned versions; only the torch wheel switches from +cpu to CUDA.
    gpu_lock.write_text(
        "\n".join(line.split("+cpu")[0] for line in lock if line.strip()) + "\n"
    )
    sh(sys.executable, "-m", "pip", "install", "-q", "uv")
    sh("uv", "venv", "-q", "-p", "3.11", str(VENV))
    sh(
        "uv",
        "pip",
        "install",
        "-q",
        "--python",
        str(VENV / "bin" / "python"),
        "-r",
        str(gpu_lock),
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


def main() -> None:
    bundle = find_bundle()
    jobs = json.loads((bundle / "jobs.json").read_text())
    runner = bundle / "_tabddpm_runner.py"
    python = build_env(bundle)
    OUT.mkdir(parents=True, exist_ok=True)

    timings = []
    for i, job in enumerate(jobs, 1):
        model = Path("/tmp") / f"{job['id']}.pkl"
        out = OUT / job["cache_name"]
        if out.exists():
            continue
        t0 = time.time()
        sh(
            str(python),
            str(runner),
            "fit",
            str(bundle / "jobs" / f"{job['id']}.parquet"),
            str(model),
            *job["fit_args"],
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
        )
        timings.append(
            {
                "id": job["id"],
                "fit_seconds": round(t_fit, 1),
                "total_seconds": round(time.time() - t0, 1),
            }
        )
        print(f"[{i}/{len(jobs)}] {job['id']} {timings[-1]}", flush=True)
        (OUT / "timings.json").write_text(json.dumps(timings, indent=1))


if __name__ == "__main__":
    main()
