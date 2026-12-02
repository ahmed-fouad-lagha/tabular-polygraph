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
    lr, hidden_layers, hidden_units
        Optimiser learning rate and denoising-MLP size (synthcity defaults:
        0.002, 3 layers of 256 units).
    weight_decay
        AdamW weight decay (synthcity default 1e-4; the original TabDDPM
        implementation uses 0).
    num_timesteps
        Number of diffusion steps T (default 1000).
    python
        Interpreter of the TabDDPM environment; defaults to
        ``$TP_TABDDPM_PYTHON``.
    """

    def _init(
        self,
        epochs: int = 1000,
        batch_size: int = 1024,
        encoder: str = "quantile",
        lr: float = 0.002,
        hidden_layers: int = 3,
        hidden_units: int = 256,
        weight_decay: float = 1e-4,
        num_timesteps: int = 1000,
        python: str | os.PathLike | None = None,
        seed: int = 0,
        **kwargs: Any,
    ) -> None:
        self._epochs = epochs
        self._batch_size = batch_size
        self._encoder = encoder
        self._lr = lr
        self._hidden_layers = hidden_layers
        self._hidden_units = hidden_units
        self._weight_decay = weight_decay
        self._num_timesteps = num_timesteps
        self._python = python
        self._seed = seed
        self._workdir = Path(tempfile.mkdtemp(prefix="tp_tabddpm_"))
        weakref.finalize(self, shutil.rmtree, self._workdir, ignore_errors=True)
        self._model_path = self._workdir / "model.pkl"
        self.fit_seconds: float | None = None
        # Runner report of the fit: time and the column types the model used.
        self.fit_info: dict = {}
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
        proc = subprocess.run(
            [self._interpreter(), str(_RUNNER), *args],
            capture_output=True,
            text=True,
            check=False,
        )
        if proc.returncode != 0:
            raise RuntimeError(f"TabDDPM runner failed:\n{proc.stderr[-3000:]}")
        return proc.stdout

    def fit_args(self) -> list[str]:
        """Runner ``fit`` options for this configuration (also used remotely)."""
        return [
            "--seed",
            str(self._seed),
            "--n-iter",
            str(self._epochs),
            "--batch-size",
            str(self._batch_size),
            "--encoder",
            self._encoder,
            "--lr",
            str(self._lr),
            "--hidden-layers",
            str(self._hidden_layers),
            "--hidden-units",
            str(self._hidden_units),
            "--weight-decay",
            str(self._weight_decay),
            "--num-timesteps",
            str(self._num_timesteps),
        ]

    def fit(self, data: pd.DataFrame) -> TabDDPMGenerator:
        self._record_schema(data)
        data_path = self._workdir / "train.parquet"
        data[self._columns].reset_index(drop=True).to_parquet(data_path, index=False)
        out = self._run("fit", str(data_path), str(self._model_path), *self.fit_args())
        self.fit_info = json.loads(out.strip().splitlines()[-1])
        self.fit_seconds = self.fit_info["fit_seconds"]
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
        df = pd.read_parquet(out_path)
        loss_path = Path(f"{out_path}.loss.csv")
        if loss_path.exists():
            self.loss_values = pd.read_csv(loss_path)
        if filters:
            df = self._apply_filters(df, filters).head(n)
        return self.restore_schema(df)

    def restore_schema(self, raw: pd.DataFrame) -> pd.DataFrame:
        """Runner output -> training column order and dtypes.

        Public so that samples produced by the runner elsewhere (e.g. on a
        remote GPU) are post-processed exactly like local ones; requires the
        training schema (``fit`` or ``_record_schema``).
        """
        df = raw[self._columns].copy()
        for col, dtype in self._dtypes.items():
            if pd.api.types.is_object_dtype(dtype) or pd.api.types.is_string_dtype(
                dtype
            ):
                df[col] = df[col].astype(str)
        return self._cast_types(df.reset_index(drop=True))
