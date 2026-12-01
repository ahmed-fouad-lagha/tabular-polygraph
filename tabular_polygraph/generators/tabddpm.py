"""
tabular_polygraph.generators.tabddpm
------------------------------------
TabDDPM (Kotelnikov et al., 2023) diffusion generator via synthcity.

synthcity pins torch 2.2, which conflicts with this package's environment,
so training and sampling run in a separate interpreter (``_tabddpm_runner``)
and data is exchanged through parquet files.  Point ``TP_TABDDPM_PYTHON`` (or
the ``python`` argument) at that interpreter; ``scripts/setup_tabddpm_env.sh``
creates it from ``requirements-tabddpm.lock``.
"""

from __future__ import annotations

import json
import logging
import os
import shutil
import subprocess
import tempfile
import weakref
from pathlib import Path
from typing import Any

import pandas as pd

from .base import BaseGenerator

logger = logging.getLogger(__name__)

TABDDPM_PYTHON_ENV = "TP_TABDDPM_PYTHON"
_RUNNER = Path(__file__).resolve().parent / "_tabddpm_runner.py"


class TabDDPMGenerator(BaseGenerator):
    """TabDDPM diffusion generator (synthcity ``ddpm`` plugin), out of process.

    Parameters
    ----------
    epochs
        synthcity ``n_iter`` (passes over the data; default 1000).
    batch_size
        Training batch size (synthcity default 1024).
    encoder
        Continuous-feature encoder: ``quantile`` (synthcity default),
        ``minmax``, ``robust`` or ``standard``.
    python
        Interpreter of the TabDDPM environment; defaults to
        ``$TP_TABDDPM_PYTHON``.
    timeout
        Seconds allowed per runner call (fit or sample); ``None`` = no limit.
        synthcity's strict sampling rejects out-of-range rows and resamples
        (up to 500 full diffusion passes), which can otherwise run for hours.
    """

    def _init(
        self,
        epochs: int = 1000,
        batch_size: int = 1024,
        encoder: str = "quantile",
        python: str | os.PathLike | None = None,
        seed: int = 0,
        timeout: float | None = None,
        **kwargs: Any,
    ) -> None:
        self._epochs = epochs
        self._batch_size = batch_size
        self._encoder = encoder
        self._python = python
        self._seed = seed
        self._timeout = timeout
        self._workdir = Path(tempfile.mkdtemp(prefix="tp_tabddpm_"))
        weakref.finalize(self, shutil.rmtree, self._workdir, ignore_errors=True)
        self._model_path = self._workdir / "model.pkl"
        self.fit_seconds: float | None = None
        self.loss_values: pd.DataFrame | None = None

    def _interpreter(self) -> str:
        python = self._python or os.environ.get(TABDDPM_PYTHON_ENV)
        if not python or not Path(python).exists():
            raise RuntimeError(
                "TabDDPM needs its own environment (synthcity pins torch 2.2). "
                "Run scripts/setup_tabddpm_env.sh and set "
                f"{TABDDPM_PYTHON_ENV} to its python interpreter."
            )
        return str(python)

    def _run(self, *args: str) -> str:
        try:
            proc = subprocess.run(
                [self._interpreter(), str(_RUNNER), *args],
                capture_output=True,
                text=True,
                check=False,
                timeout=self._timeout,
            )
        except subprocess.TimeoutExpired as exc:
            raise RuntimeError(
                f"TabDDPM runner '{args[0]}' exceeded {self._timeout}s"
            ) from exc
        if proc.returncode != 0:
            raise RuntimeError(f"TabDDPM runner failed:\n{proc.stderr[-3000:]}")
        return proc.stdout

    def fit(self, data: pd.DataFrame) -> TabDDPMGenerator:
        self._record_schema(data)
        data_path = self._workdir / "train.parquet"
        data[self._columns].reset_index(drop=True).to_parquet(data_path, index=False)
        out = self._run(
            "fit",
            str(data_path),
            str(self._model_path),
            "--seed",
            str(self._seed),
            "--n-iter",
            str(self._epochs),
            "--batch-size",
            str(self._batch_size),
            "--encoder",
            self._encoder,
        )
        self.fit_seconds = json.loads(out.strip().splitlines()[-1])["fit_seconds"]
        self._fitted = True
        return self

    def _generate(
        self,
        n: int,
        filters: dict | None = None,
        seed: int | None = None,
    ) -> pd.DataFrame:
        out_path = self._workdir / "sample.parquet"
        sample_n = n * 10 if filters else n
        self._run(
            "sample",
            str(self._model_path),
            str(out_path),
            "--n",
            str(sample_n),
            "--seed",
            str(self._seed if seed is None else seed),
        )
        df = pd.read_parquet(out_path)[self._columns]
        loss_path = Path(f"{out_path}.loss.csv")
        if loss_path.exists():
            self.loss_values = pd.read_csv(loss_path)
        if filters:
            df = self._apply_filters(df, filters).head(n)
        for col, dtype in self._dtypes.items():
            if pd.api.types.is_object_dtype(dtype) or pd.api.types.is_string_dtype(
                dtype
            ):
                df[col] = df[col].astype(str)
        return self._cast_types(df.reset_index(drop=True))
