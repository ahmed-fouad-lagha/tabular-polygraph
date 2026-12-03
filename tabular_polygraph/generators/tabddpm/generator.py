"""
tabular_polygraph.generators.tabddpm.generator
----------------------------------------------
TabDDPM (Kotelnikov et al., ICML 2023): Gaussian diffusion on quantile-
normalised numeric columns and multinomial diffusion on categorical columns.

The model is in ``model``, checked against the reference
implementation: the TabDDPM baseline of TabSyn (Zhang et al., ICLR 2024),
which is the authors' code (yandex-research/tab-ddpm) without label
conditioning.  Data handling and the training loop follow the authors' code
(``scripts/train.py``, ``scripts/sample.py``, ``lib/data.py``):

* column types are declared, not inferred: non-numeric (and boolean) columns
  are categorical and always use multinomial diffusion;
* numeric columns use ``QuantileTransformer(output_distribution="normal")``
  with ``n_quantiles = max(min(n // 30, 1000), 10)``;
* training runs ``steps`` gradient steps of AdamW over batches reshuffled each
  epoch (a batch larger than the table is the whole table), with the learning
  rate decayed linearly to 0 over the steps; sampling uses the final weights
  (the reference keeps an EMA copy but does not sample from it);
* after sampling, numeric columns whose training values are integers with at
  most 32 distinct values are snapped to the nearest training value
  (``round_columns`` of the authors' ``scripts/sample.py``).

The default hyperparameters (``DEFAULT_HYPERPARAMETERS``) are the
configuration TabDDPM's first author recommends as a starting point for any
dataset: the authors tune TabDDPM per dataset and publish no general default.

Generation is unconditional, like that configuration (``is_y_cond = false``)
and the other generators here: the label is generated as a categorical
column.  All randomness runs in a
forked torch RNG seeded with the generator's seed, so the global RNG state is
left untouched.
"""

from __future__ import annotations

import time
import warnings
from collections.abc import Iterator
from contextlib import contextmanager
from typing import Any

import numpy as np
import pandas as pd

from ..base import BaseGenerator

# Steps between progress lines when ``verbose``.
VERBOSE_EVERY = 1000

# Integer-valued numeric columns with at most this many distinct training
# values are snapped to the nearest training value after sampling.
ROUND_COLUMNS_MAX_UNIQUE = 32

# TabDDPM has no official default configuration.  Asked for one, its first
# author recommended the tuned configuration for the Abalone dataset as a
# starting point for any dataset ("on the most datasets even small MLP should
# be good enough"; yandex-research/tab-ddpm issue #29, 2023-11-09):
# exp/abalone/ddpm_cb_best/config.toml at b476257.  It is unconditional and
# uses quantile normalisation; dim_t is MLPDiffusion's default.
#
# Two other published configurations failed on our tables (in the authors'
# code too): TabSyn's (100,000 steps, MLP 1024-2048-2048-1024, lr 1.8e-3)
# diverged in sampling on Credit (43% of continuous values at the real
# min/max, real 9.6%; mean KS 0.31), and the authors' Adult configuration
# (MLP 256-1024x4-256, lr 2.0e-3) did not learn the numeric columns of
# Online Purchases (Gaussian loss stuck near 1; 98.8% at the min/max).
DEFAULT_HYPERPARAMETERS: dict[str, Any] = {
    "steps": 30_000,
    "batch_size": 4096,
    "lr": 0.0003442062504112041,
    "weight_decay": 0.0,
    "num_timesteps": 100,
    "d_layers": (512, 128),
    "dim_t": 128,
}


def _is_categorical(col: pd.Series) -> bool:
    return not pd.api.types.is_numeric_dtype(col) or pd.api.types.is_bool_dtype(col)


class TabDDPMGenerator(BaseGenerator):
    """TabDDPM diffusion generator (requires the ``tabddpm`` extra: torch).

    Parameters
    ----------
    Defaults are ``DEFAULT_HYPERPARAMETERS``.

    steps
        Number of gradient steps.
    batch_size
        Training batch size.
    lr
        Initial AdamW learning rate, decayed linearly to 0.
    weight_decay
        AdamW weight decay.
    num_timesteps
        Number of diffusion steps T.
    d_layers
        Widths of the denoising MLP's hidden layers (rtdl ``MLP``: the middle
        layers must be equal).
    dim_t
        Width of the input projection and timestep embedding.
    device
        Torch device; default ``cuda`` when available, else ``cpu``.
    seed
        Seed of training (``fit``).  ``generate`` draws a fresh sample unless
        it is given a seed, like the other generators.
    verbose
        Print the mean loss every ``VERBOSE_EVERY`` steps while training.
    """

    def _init(
        self,
        steps: int = DEFAULT_HYPERPARAMETERS["steps"],
        batch_size: int = DEFAULT_HYPERPARAMETERS["batch_size"],
        lr: float = DEFAULT_HYPERPARAMETERS["lr"],
        weight_decay: float = DEFAULT_HYPERPARAMETERS["weight_decay"],
        num_timesteps: int = DEFAULT_HYPERPARAMETERS["num_timesteps"],
        d_layers: tuple[int, ...] = DEFAULT_HYPERPARAMETERS["d_layers"],
        dim_t: int = DEFAULT_HYPERPARAMETERS["dim_t"],
        device: str | None = None,
        seed: int = 0,
        verbose: bool = False,
        **kwargs: Any,
    ) -> None:
        if kwargs:  # e.g. ``epochs``: TabDDPM's budget is ``steps``
            raise TypeError(f"unexpected TabDDPM arguments: {sorted(kwargs)}")
        self._steps = steps
        self._batch_size = batch_size
        self._lr = lr
        self._weight_decay = weight_decay
        self._num_timesteps = num_timesteps
        self._d_layers = tuple(int(u) for u in d_layers)
        self._dim_t = dim_t
        self._device_name = device
        self._seed = seed
        self._verbose = verbose
        self._numeric: list[str] = []
        self._categorical: list[str] = []
        self._levels: dict[str, list] = {}
        self._quantile: Any = None
        self._round_values: dict[str, np.ndarray] = {}
        self.fit_seconds: float | None = None
        self.fit_info: dict = {}
        self.loss_values: pd.DataFrame | None = None

    # -- helpers --------------------------------------------------------------

    @staticmethod
    def _torch():
        try:
            import torch
        except ImportError:
            raise ImportError(
                "TabDDPM needs torch: pip install 'tabular-polygraph[tabddpm]'"
            ) from None
        return torch

    def _device(self):
        torch = self._torch()
        name = self._device_name or ("cuda" if torch.cuda.is_available() else "cpu")
        return torch.device(name)

    @contextmanager
    def _seeded(self, seed: int) -> Iterator[None]:
        """Torch RNG seeded with ``seed`` inside, restored afterwards."""
        torch = self._torch()
        device = self._device()
        devices = [device.index or 0] if device.type == "cuda" else []
        with torch.random.fork_rng(devices=devices):
            torch.manual_seed(seed)
            yield

    def _encode(self, df: pd.DataFrame) -> np.ndarray:
        """Numeric columns (quantile-normalised) followed by category codes."""
        parts = []
        if self._numeric:
            parts.append(self._quantile.transform(df[self._numeric].to_numpy(float)))
        for col in self._categorical:
            index = {level: i for i, level in enumerate(self._levels[col])}
            parts.append(df[col].map(index).to_numpy(float)[:, None])
        return np.concatenate(parts, axis=1)

    def _decode(self, z: np.ndarray) -> pd.DataFrame:
        n_num = len(self._numeric)
        out = {}
        if n_num:
            values = self._quantile.inverse_transform(z[:, :n_num])
            for j, col in enumerate(self._numeric):
                out[col] = values[:, j]
                if col in self._round_values:
                    grid = self._round_values[col]
                    nearest = np.abs(values[:, j][:, None] - grid[None, :]).argmin(
                        axis=1
                    )
                    out[col] = grid[nearest]
        for j, col in enumerate(self._categorical):
            levels = np.asarray(self._levels[col], dtype=object)
            values = pd.Series(levels[z[:, n_num + j].astype(int)])
            dtype = self._dtypes[col]
            out[col] = (
                values if pd.api.types.is_object_dtype(dtype) else values.astype(dtype)
            )
        return pd.DataFrame(out)[self._columns]

    # -- fit / generate -------------------------------------------------------

    def fit(self, data: pd.DataFrame) -> TabDDPMGenerator:
        from sklearn.preprocessing import QuantileTransformer

        from .model import GaussianMultinomialDiffusion

        torch = self._torch()
        self._record_schema(data)
        frame = data[self._columns].reset_index(drop=True)
        if frame.isna().any().any():
            missing = frame.columns[frame.isna().any()].tolist()
            raise ValueError(f"TabDDPM does not handle missing values: {missing}")

        self._categorical = [c for c in self._columns if _is_categorical(frame[c])]
        self._numeric = [c for c in self._columns if c not in self._categorical]
        self._levels = {
            c: sorted(frame[c].unique().tolist(), key=str) for c in self._categorical
        }
        self._round_values = {}
        for col in self._numeric:
            unique = np.unique(frame[col].to_numpy(float))
            if len(unique) <= ROUND_COLUMNS_MAX_UNIQUE and np.all(
                unique == np.round(unique)
            ):
                self._round_values[col] = unique
        if self._numeric:
            self._quantile = QuantileTransformer(
                output_distribution="normal",
                n_quantiles=max(min(len(frame) // 30, 1000), 10),
                subsample=1_000_000_000,
                random_state=self._seed,
            ).fit(frame[self._numeric].to_numpy(float))

        device = self._device()
        x = torch.tensor(self._encode(frame), dtype=torch.float32, device=device)
        category_sizes = [len(self._levels[c]) for c in self._categorical] or [0]

        t0 = time.time()
        with self._seeded(self._seed):
            self._model = GaussianMultinomialDiffusion(
                num_numerical_features=len(self._numeric),
                num_categorical_features=category_sizes,
                d_layers=self._d_layers,
                dim_t=self._dim_t,
                num_timesteps=self._num_timesteps,
                device=device,
            ).to(device)
            self.loss_values = self._train(x)
        self.fit_seconds = round(time.time() - t0, 1)
        self.fit_info = {
            "fit_seconds": self.fit_seconds,
            "device": str(device),
            "categorical": self._categorical,
            "n_numerical": len(self._numeric),
            "category_sizes": [s for s in category_sizes if s > 0],
        }
        self._fitted = True
        return self

    def _train(self, x, log_every: int = 100) -> pd.DataFrame:
        """``steps`` AdamW steps over shuffled batches, lr decayed linearly.

        The mean loss is recorded every ``log_every`` steps and after the
        last step (so the trace ends at ``steps``)."""
        torch = self._torch()
        model = self._model
        optimizer = torch.optim.AdamW(
            model.parameters(), lr=self._lr, weight_decay=self._weight_decay
        )
        model.train()
        history, sums, count = [], np.zeros(2), 0
        step, n = 0, len(x)
        while step < self._steps:
            order = torch.randperm(n, device=x.device)
            for start in range(0, n, self._batch_size):
                if step >= self._steps:
                    break
                batch = x[order[start : start + self._batch_size]]
                optimizer.zero_grad()
                loss_multi, loss_gauss = model.mixed_loss(batch)
                (loss_multi + loss_gauss).backward()
                optimizer.step()
                for group in optimizer.param_groups:
                    group["lr"] = self._lr * (1 - step / self._steps)
                sums += (loss_multi.item() * len(batch), loss_gauss.item() * len(batch))
                count += len(batch)
                step += 1
                if step % log_every == 0 or step == self._steps:
                    mloss, gloss = sums / count
                    history.append((step, mloss, gloss, mloss + gloss))
                    sums, count = np.zeros(2), 0
                    if self._verbose and (
                        step % VERBOSE_EVERY == 0 or step == self._steps
                    ):
                        print(
                            f"TabDDPM step {step}/{self._steps}: "
                            f"loss {mloss + gloss:.4f}",
                            flush=True,
                        )
        model.eval()
        return pd.DataFrame(history, columns=["step", "mloss", "gloss", "loss"])

    def _generate(
        self,
        n: int,
        filters: dict | None = None,
        seed: int | None = None,
    ) -> pd.DataFrame:
        sample_n = n * 10 if filters else n
        if seed is None:
            seed = int(np.random.default_rng().integers(2**63))
        with self._seeded(seed):
            z = self._model.sample_all(sample_n).numpy()
        df = self._decode(z)
        if filters:
            df = self._apply_filters(df, filters)
            if len(df) < n:
                warnings.warn(
                    f"Requested {n} rows but filters yielded only {len(df)}",
                    stacklevel=3,
                )
            df = df.head(n)
        return self._cast_types(df.reset_index(drop=True))
