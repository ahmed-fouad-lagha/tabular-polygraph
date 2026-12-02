"""Create the synthcity reference for the TabDDPM port (tabddpm_synthcity.npz).

Run with an interpreter that has synthcity==0.2.12 installed::

    python tests/fixtures/make_tabddpm_reference.py

It builds synthcity's GaussianMultinomialDiffusion with random weights, then
stores the denoiser weights, fixed inputs, the outputs of each diffusion
function on them, one training loss and one ancestral sample drawn under a
fixed seed.  ``tests/generators/test_tabddpm_parity.py`` loads the weights into
``tabular_polygraph.generators._tabddpm_model`` and checks it reproduces them.
"""

from __future__ import annotations

from importlib.metadata import version
from pathlib import Path

import numpy as np
import torch
from synthcity.plugins.core.models.tabular_ddpm.gaussian_multinomial_diffsuion import (
    GaussianMultinomialDiffusion,
)
from synthcity.plugins.core.models.tabular_ddpm.utils import index_to_log_onehot

CONFIG = {
    "n_num": 3,
    "categories": [3, 4],
    "layers": 2,
    "units": 32,
    "timesteps": 20,
    "dim_emb": 16,
}
OUT = Path(__file__).with_name("tabddpm_synthcity.npz")


def main() -> None:
    assert version("synthcity") == "0.2.12", version("synthcity")
    c = CONFIG
    torch.manual_seed(0)
    model = GaussianMultinomialDiffusion(
        num_numerical_features=c["n_num"],
        num_categorical_features=c["categories"],
        model_type="mlp",
        model_params={
            "n_layers_hidden": c["layers"],
            "n_units_hidden": c["units"],
            "dropout": 0.0,
        },
        num_timesteps=c["timesteps"],
        dim_emb=c["dim_emb"],
    )
    # Random (non-default) weights so that every layer matters.
    torch.manual_seed(1)
    for p in model.denoise_fn.parameters():
        p.data = torch.randn_like(p) * 0.3
    weights = [p.detach().numpy() for p in model.denoise_fn.parameters()]

    torch.manual_seed(2)
    b = 16
    x_num = torch.randn(b, c["n_num"])
    x_cat = torch.stack([torch.randint(0, k, (b,)) for k in c["categories"]], dim=1)
    t = torch.randint(0, c["timesteps"], (b,))
    noise = torch.randn(b, c["n_num"])
    log_x_cat = index_to_log_onehot(x_cat, np.array(c["categories"]))
    torch.manual_seed(3)
    log_x_cat_t = model.q_sample(log_x_cat, t)  # categorical draw
    x_num_t = model.gaussian_q_sample(x_num, t, noise=noise)

    with torch.no_grad():
        out = model.denoise_fn(torch.cat([x_num_t, log_x_cat_t], dim=1), t)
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
        **{f"w{i}": w for i, w in enumerate(weights)},
        n_weights=len(weights),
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
        torch_version=torch.__version__,
    )
    print(f"wrote {OUT}")


if __name__ == "__main__":
    main()
