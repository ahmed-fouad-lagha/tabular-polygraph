"""Create the reference for the TabDDPM port (tabddpm_reference.npz).

The reference implementation is TabSyn's TabDDPM baseline (the authors' code
with label conditioning removed).  Clone it and run::

    git clone https://github.com/amazon-science/tabsyn .references/tabsyn
    git -C .references/tabsyn checkout cb5ac0f74ec36ee88e7a974a393dfbef50d42da7
    python tests/fixtures/make_tabddpm_reference.py .references/tabsyn

It builds TabSyn's ``GaussianMultinomialDiffusion`` with an ``MLPDiffusion``
denoiser of unequal layer widths and random weights, then stores the denoiser
weights (under the port's parameter names), fixed inputs, the outputs of each
diffusion function on them, one training loss and one ancestral sample drawn
under a fixed seed.  ``tests/generators/test_tabddpm_parity.py`` loads the
weights into ``tabular_polygraph.generators._tabddpm_model`` and checks it
reproduces them.
"""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import numpy as np
import torch

COMMIT = "cb5ac0f74ec36ee88e7a974a393dfbef50d42da7"
CONFIG = {
    "n_num": 3,
    "categories": [3, 4],
    "d_layers": [16, 32, 32, 24],  # unequal widths, as in TabSyn's 1024-2048-2048-1024
    "timesteps": 20,
    "dim_t": 16,
}
OUT = Path(__file__).with_name("tabddpm_reference.npz")


def port_names(reference: dict, n_layers: int) -> dict:
    """TabSyn ``MLPDiffusion`` parameter names -> the port's ``DiffusionModel``."""
    mapping = {
        "proj.weight": "proj.weight",
        "proj.bias": "proj.bias",
        "time_embed.0.weight": "time_emb.fc.0.weight",
        "time_embed.0.bias": "time_emb.fc.0.bias",
        "time_embed.2.weight": "time_emb.fc.2.weight",
        "time_embed.2.bias": "time_emb.fc.2.bias",
        "mlp.head.weight": f"model.{2 * n_layers}.weight",
        "mlp.head.bias": f"model.{2 * n_layers}.bias",
    }
    for i in range(n_layers):
        for kind in ("weight", "bias"):
            mapping[f"mlp.blocks.{i}.linear.{kind}"] = f"model.{2 * i}.{kind}"
    if set(mapping) != set(reference):
        raise KeyError(sorted(set(mapping) ^ set(reference)))
    return {mapping[k]: v for k, v in reference.items()}


def main(tabsyn: Path) -> None:
    head = subprocess.run(
        ["git", "-C", str(tabsyn), "rev-parse", "HEAD"],
        capture_output=True,
        text=True,
        check=True,
    ).stdout.strip()
    assert head == COMMIT, f"{tabsyn} is at {head}, expected {COMMIT}"
    sys.path.insert(0, str(tabsyn))
    from baselines.tabddpm.models.gaussian_multinomial_distribution import (
        GaussianMultinomialDiffusion,
    )
    from baselines.tabddpm.models.modules import MLPDiffusion
    from baselines.tabddpm.models.utils import index_to_log_onehot

    c = CONFIG
    categories = np.array(c["categories"])
    torch.manual_seed(0)
    denoiser = MLPDiffusion(
        d_in=c["n_num"] + int(categories.sum()),
        num_classes=0,
        is_y_cond=False,
        rtdl_params={"d_layers": list(c["d_layers"]), "dropout": 0.0},
        dim_t=c["dim_t"],
    )
    model = GaussianMultinomialDiffusion(
        num_classes=categories,
        num_numerical_features=c["n_num"],
        denoise_fn=denoiser,
        num_timesteps=c["timesteps"],
        gaussian_loss_type="mse",
        scheduler="cosine",
    )
    # Random (non-default) weights so that every layer matters.
    torch.manual_seed(1)
    for p in denoiser.parameters():
        p.data = torch.randn_like(p) * 0.3
    weights = port_names(
        {k: v.detach().numpy() for k, v in denoiser.state_dict().items()},
        len(c["d_layers"]),
    )

    torch.manual_seed(2)
    b = 16
    x_num = torch.randn(b, c["n_num"])
    x_cat = torch.stack([torch.randint(0, k, (b,)) for k in c["categories"]], dim=1)
    t = torch.randint(0, c["timesteps"], (b,))
    noise = torch.randn(b, c["n_num"])
    log_x_cat = index_to_log_onehot(x_cat, categories)
    torch.manual_seed(3)
    log_x_cat_t = model.q_sample(log_x_cat, t)  # categorical draw
    x_num_t = model.gaussian_q_sample(x_num, t, noise=noise)

    model.eval()
    with torch.no_grad():
        out = denoiser(torch.cat([x_num_t, log_x_cat_t], dim=1), t)
        out_num, out_cat = out[:, : c["n_num"]], out[:, c["n_num"] :]
        p_mv = model.gaussian_p_mean_variance(out_num, x_num_t, t)
        ref = {
            "denoise": out,
            "q_posterior": model.q_posterior(log_x_cat, log_x_cat_t, t),
            "p_pred": model.p_pred(out_cat, log_x_cat_t, t),
            "p_mean": p_mv["mean"],
            "p_log_variance": p_mv["log_variance"],
            "p_pred_xstart": p_mv["pred_xstart"],
            "compute_Lt": model.compute_Lt(out_cat, log_x_cat, log_x_cat_t, t),
            "kl_prior": model.kl_prior(log_x_cat),
        }
        torch.manual_seed(4)
        loss_multi, loss_gauss = model.mixed_loss(
            torch.cat([x_num, x_cat.float()], dim=1)
        )
        torch.manual_seed(5)
        sample = model.sample(64)

    np.savez_compressed(
        OUT,
        **{f"w:{name}": w for name, w in weights.items()},
        d_layers=np.array(c["d_layers"]),
        dim_t=c["dim_t"],
        timesteps=c["timesteps"],
        categories=categories,
        x_num=x_num.numpy(),
        x_cat=x_cat.numpy(),
        t=t.numpy(),
        noise=noise.numpy(),
        log_x_cat_t=log_x_cat_t.numpy(),
        x_num_t=x_num_t.numpy(),
        **{k: v.detach().numpy() for k, v in ref.items()},
        loss_multi=loss_multi.detach().numpy(),
        loss_gauss=loss_gauss.detach().numpy(),
        sample=sample.numpy(),
        tabsyn_commit=COMMIT,
        torch_version=torch.__version__,
    )
    print(f"wrote {OUT}")


if __name__ == "__main__":
    main(Path(sys.argv[1]) if len(sys.argv) > 1 else Path(".references/tabsyn"))
