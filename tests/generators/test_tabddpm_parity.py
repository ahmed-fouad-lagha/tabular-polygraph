"""The TabDDPM port reproduces synthcity 0.2.12.

``tests/fixtures/tabddpm_synthcity.npz`` holds synthcity's denoiser weights,
fixed inputs and its outputs (see ``make_tabddpm_reference.py``).  Loading the
same weights into the port must give the same outputs: every diffusion
function to float tolerance, and the seeded training loss and ancestral
sample exactly as far as torch's CPU random streams agree.
"""

from pathlib import Path

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from tabular_polygraph.generators._tabddpm_model import (  # noqa: E402
    GaussianMultinomialDiffusion,
    index_to_log_onehot,
)

REF = np.load(Path(__file__).parents[1] / "fixtures" / "tabddpm_synthcity.npz")
CATEGORIES = [3, 4]


@pytest.fixture(scope="module")
def model():
    m = GaussianMultinomialDiffusion(
        num_numerical_features=3,
        num_categorical_features=CATEGORIES,
        n_layers_hidden=2,
        n_units_hidden=32,
        num_timesteps=20,
        dim_emb=16,
    )
    params = list(m.denoise_fn.parameters())
    assert len(params) == int(REF["n_weights"])
    with torch.no_grad():
        for i, p in enumerate(params):
            weight = torch.from_numpy(REF[f"w{i}"])
            assert p.shape == weight.shape, i
            p.copy_(weight)
    return m.eval()


def _t(name):
    return torch.from_numpy(REF[name])


@pytest.fixture(scope="module")
def inputs():
    x_cat = _t("x_cat")
    return {
        "x_num": _t("x_num"),
        "x_cat": x_cat,
        "t": _t("t"),
        "log_x_cat": index_to_log_onehot(x_cat, np.array(CATEGORIES)),
        "log_x_cat_t": _t("log_x_cat_t"),
        "x_num_t": _t("x_num_t"),
        "noise": _t("noise"),
    }


def _close(actual, name, atol=1e-5):
    np.testing.assert_allclose(actual.detach().numpy(), REF[name], rtol=1e-5, atol=atol)


def test_forward_diffusion(model, inputs):
    x_num_t = model.gaussian_q_sample(inputs["x_num"], inputs["t"], inputs["noise"])
    _close(x_num_t, "x_num_t")


def test_denoiser_and_posteriors(model, inputs):
    t, log_x_cat, log_x_cat_t = inputs["t"], inputs["log_x_cat"], inputs["log_x_cat_t"]
    with torch.no_grad():
        out = model.denoise_fn(torch.cat([inputs["x_num_t"], log_x_cat_t], dim=1), t)
        out_num, out_cat = out[:, :3], out[:, 3:]
        p_mv = model.gaussian_p_mean_variance(out_num, inputs["x_num_t"], t)
        _close(out, "denoise")
        _close(model.q_posterior(log_x_cat, log_x_cat_t, t), "q_posterior")
        _close(model.p_pred(out_cat, log_x_cat_t, t), "p_pred")
        _close(p_mv["mean"], "p_mean")
        _close(p_mv["log_variance"], "p_log_variance")
        _close(p_mv["pred_xstart"], "p_pred_xstart")
        _close(model.compute_Lt(out_cat, log_x_cat, log_x_cat_t, t), "compute_Lt")
        _close(model.kl_prior(log_x_cat), "kl_prior")


def test_training_loss_under_the_same_seed(model, inputs):
    torch.manual_seed(4)
    with torch.no_grad():
        loss_multi, loss_gauss = model.mixed_loss(
            torch.cat([inputs["x_num"], inputs["x_cat"].float()], dim=1)
        )
    _close(loss_multi, "loss_multi")
    _close(loss_gauss, "loss_gauss")


def test_ancestral_sample_under_the_same_seed(model):
    torch.manual_seed(5)
    sample = model.sample(64)
    np.testing.assert_array_equal(sample[:, 3:].numpy(), REF["sample"][:, 3:])
    # Random weights make the chain grow to ~1e5; float32 rounding differs
    # between CPUs (BLAS, instruction set), so the match is relative.
    np.testing.assert_allclose(
        sample[:, :3].numpy(), REF["sample"][:, :3], rtol=1e-4, atol=1e-4
    )
