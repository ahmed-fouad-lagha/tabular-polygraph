"""
tabular_polygraph.generators.tabddpm
------------------------------------
TabDDPM (Kotelnikov et al., ICML 2023): Gaussian diffusion on quantile-
normalised numeric columns and multinomial diffusion on categorical columns.

The model is in ``_tabddpm_model`` (ported from synthcity 0.2.12, Apache-2.0).
Data handling and the training loop follow the original implementation
(yandex-research/tab-ddpm):

* column types are declared, not inferred: non-numeric (and boolean) columns
  are categorical and always use multinomial diffusion;
* numeric columns use ``QuantileTransformer(output_distribution="normal")``
  with ``n_quantiles = max(min(n // 30, 1000), 10)``;
* training runs ``steps`` gradient steps of AdamW over batches reshuffled each
  epoch, with the learning rate decayed linearly to 0 over the steps;
* after sampling, numeric columns whose training values are integers with at
  most 32 distinct values are snapped to the nearest training value
  (``round_columns``).

Generation is unconditional (no label conditioning).  All randomness runs in a
forked torch RNG seeded with the generator's seed, so the global RNG state is
left untouched.
"""

from __future__ import annotations

import time
from collections.abc import Iterator
from contextlib import contextmanager
from typing import Any

import numpy as np
import pandas as pd

from .base import BaseGenerator

# Integer-valued numeric columns with at most this many distinct training
# values are snapped to the nearest training value after sampling.
ROUND_COLUMNS_MAX_UNIQUE = 32


def _is_categorical(col: pd.Series) -> bool:
    return not pd.api.types.is_numeric_dtype(col) or pd.api.types.is_bool_dtype(col)


class TabDDPMGenerator(BaseGenerator):
    """TabDDPM diffusion generator (requires the ``tabddpm`` extra: torch).

    Parameters
    ----------
    steps
        Number of gradient steps (default 30,000, as in the TabDDPM paper).
    batch_size
        Training batch size (default 1024).
    lr
        Initial AdamW learning rate, decayed linearly to 0 (default 0.002).
    weight_decay
        AdamW weight decay (default 1e-4, synthcity's; the original
        implementation's tuned configurations use 0).
    num_timesteps
        Number of diffusion steps T (default 1000).
    hidden_layers, hidden_units
        Denoising MLP size (default 3 layers of 256 units).
    dim_embed
        Width of the input projection and timestep embedding (default 128).
    device
        Torch device; default ``cuda`` when available, else ``cpu``.
    seed
        Seed of training (``fit``) and, unless ``generate`` gets one, sampling.
    """

    def _init(
        self,
        steps: int = 30_000,
        batch_size: int = 1024,
        lr: float = 0.002,
        weight_decay: float = 1e-4,
        num_timesteps: int = 1000,
        hidden_layers: int = 3,
        hidden_units: int = 256,
        dim_embed: int = 128,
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
        self._hidden_layers = hidden_layers
        self._hidden_units = hidden_units
        self._dim_embed = dim_embed
        self._device_name = device
        self._seed = seed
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

        from ._tabddpm_model import GaussianMultinomialDiffusion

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
                n_layers_hidden=self._hidden_layers,
                n_units_hidden=self._hidden_units,
                num_timesteps=self._num_timesteps,
                dim_emb=self._dim_embed,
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
        """``steps`` AdamW steps over shuffled batches, lr decayed linearly."""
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
                if step % log_every == 0:
                    mloss, gloss = sums / count
                    history.append((step, mloss, gloss, mloss + gloss))
                    sums, count = np.zeros(2), 0
        model.eval()
        return pd.DataFrame(history, columns=["step", "mloss", "gloss", "loss"])

    def _generate(
        self,
        n: int,
        filters: dict | None = None,
        seed: int | None = None,
    ) -> pd.DataFrame:
        sample_n = n * 10 if filters else n
        with self._seeded(self._seed if seed is None else seed):
            z = self._model.sample_all(sample_n).numpy()
        df = self._decode(z)
        if filters:
            df = self._apply_filters(df, filters).head(n)
        return self._cast_types(df.reset_index(drop=True))
