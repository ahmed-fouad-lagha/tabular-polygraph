"""Out-of-process TabDDPM (synthcity) runner.

synthcity pins torch 2.2, which conflicts with the main environment, so
:class:`tabular_polygraph.generators.TabDDPMGenerator` runs this file with the
interpreter of a separate environment (see ``scripts/setup_tabddpm_env.sh``).
It must therefore import nothing from ``tabular_polygraph``.

Commands::

    python _tabddpm_runner.py fit    DATA.parquet MODEL.pkl --seed 0 --n-iter 1000 \
        --batch-size 1024 --encoder quantile [--lr 0.002] \
        [--hidden-layers 3 --hidden-units 256]
    python _tabddpm_runner.py sample MODEL.pkl OUT.parquet --n 2000 --seed 0

``fit`` prints one JSON line with the fit time; ``sample`` writes the rows and
the training loss history (``OUT.parquet.loss.csv``) when available.
"""

from __future__ import annotations

import argparse
import json
import random
import tempfile
import time
from pathlib import Path

import numpy as np
import pandas as pd


def _seed_everything(seed: int) -> None:
    import torch

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def _fit(args: argparse.Namespace) -> None:
    from synthcity.plugins import Plugins
    from synthcity.plugins.core.dataloader import GenericDataLoader
    from synthcity.plugins.core.models.tabular_encoder import TabularEncoder
    from synthcity.utils.serialization import save_to_file

    _seed_everything(args.seed)
    real = pd.read_parquet(args.data)
    t0 = time.time()
    plugin = Plugins().get(
        "ddpm",
        n_iter=args.n_iter,
        batch_size=args.batch_size,
        lr=args.lr,
        model_params={
            "n_layers_hidden": args.hidden_layers,
            "n_units_hidden": args.hidden_units,
            "dropout": 0.0,
        },
        continuous_encoder=args.encoder,
        random_state=args.seed,
        workspace=Path(tempfile.mkdtemp(prefix="tabddpm_ws_")),
    )
    if args.encoder != "quantile":
        # synthcity always injects ``random_state`` into the continuous-encoder
        # parameters, which scalers such as MinMaxScaler reject.
        plugin.encoder = TabularEncoder(
            continuous_encoder=args.encoder,
            cont_encoder_params={},
            categorical_encoder="none",
            cat_encoder_params={},
        )
    plugin.fit(GenericDataLoader(real))
    save_to_file(args.model, plugin)
    print(json.dumps({"fit_seconds": round(time.time() - t0, 1)}))


def _sample(args: argparse.Namespace) -> None:
    from synthcity.utils.serialization import load_from_file

    _seed_everything(args.seed)
    plugin = load_from_file(args.model)
    syn = plugin.generate(count=args.n, random_state=args.seed).dataframe()
    syn.to_parquet(args.out, index=False)
    losses = getattr(getattr(plugin, "model", None), "loss_history", None)
    if isinstance(losses, pd.DataFrame) and not losses.empty:
        losses.to_csv(f"{args.out}.loss.csv", index=False)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = ap.add_subparsers(dest="command", required=True)

    f = sub.add_parser("fit")
    f.add_argument("data")
    f.add_argument("model")
    f.add_argument("--seed", type=int, default=0)
    f.add_argument("--n-iter", type=int, default=1000)
    f.add_argument("--batch-size", type=int, default=1024)
    f.add_argument("--encoder", default="quantile")
    # synthcity TabDDPM defaults
    f.add_argument("--lr", type=float, default=0.002)
    f.add_argument("--hidden-layers", type=int, default=3)
    f.add_argument("--hidden-units", type=int, default=256)
    f.set_defaults(func=_fit)

    s = sub.add_parser("sample")
    s.add_argument("model")
    s.add_argument("out")
    s.add_argument("--n", type=int, required=True)
    s.add_argument("--seed", type=int, default=0)
    s.set_defaults(func=_sample)

    args = ap.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
