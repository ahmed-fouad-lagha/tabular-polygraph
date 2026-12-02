"""TabDDPM model: Gaussian diffusion for numeric features and multinomial
diffusion for categorical features (Kotelnikov et al., ICML 2023).

Reference implementation: the TabDDPM baseline of TabSyn (Zhang et al., ICLR
2024; https://github.com/amazon-science/tabsyn at commit cb5ac0f,
``baselines/tabddpm/models``, Apache License 2.0), which is the authors' code
(https://github.com/yandex-research/tab-ddpm, MIT License, Copyright (c) 2022
Akim Kotelnikov) with label conditioning removed.  The authors' code builds on
openai/guided-diffusion and ehoogeboom/multinomial_diffusion.  This port was
first written from synthcity 0.2.12 (Apache License 2.0), whose diffusion core
is the same code; ``tests/generators/test_tabddpm_parity.py`` checks it
against the TabSyn implementation.

Only the configuration TabDDPM uses is kept: MSE loss on the predicted noise
(``eps`` parametrisation), ``x0`` parametrisation and the ``vb_stochastic``
loss for the multinomial part, uniform timestep sampling, the cosine
schedule, ancestral sampling, and the MLP denoiser (``MLPDiffusion``).
Unused paths (KL Gaussian loss, ``vb_all``, importance sampling, DDIM, ELBO
evaluation, label conditioning, the ResNet denoiser) are omitted.  The
numerical code of what remains is unchanged.
"""

# Notice of yandex-research/tab-ddpm, from which this code derives:
#
# MIT License
#
# Copyright (c) 2022 Akim Kotelnikov
#
# Permission is hereby granted, free of charge, to any person obtaining a copy
# of this software and associated documentation files (the "Software"), to deal
# in the Software without restriction, including without limitation the rights
# to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
# copies of the Software, and to permit persons to whom the Software is
# furnished to do so, subject to the following conditions:
#
# The above copyright notice and this permission notice shall be included in all
# copies or substantial portions of the Software.
#
# THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
# IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
# FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
# AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
# LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
# OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
# SOFTWARE.

from __future__ import annotations

import math

import numpy as np
import torch
import torch.nn.functional as F
from torch import Tensor, nn

# --- utilities (models/utils.py) -------------------------------------------


def sum_except_batch(x: Tensor, num_dims: int = 1) -> Tensor:
    return x.reshape(*x.shape[:num_dims], -1).sum(-1)


def mean_flat(tensor: Tensor) -> Tensor:
    return tensor.mean(dim=list(range(1, len(tensor.shape))))


def ohe_to_categories(ohe: Tensor, K: np.ndarray) -> Tensor:
    K_t = torch.from_numpy(K)
    indices = torch.cat([torch.zeros((1,)), K_t.cumsum(dim=0)], dim=0).int().tolist()
    res = []
    for i in range(len(indices) - 1):
        res.append(ohe[:, indices[i] : indices[i + 1]].argmax(dim=1))
    return torch.stack(res, dim=1)


def log_1_min_a(a: Tensor) -> Tensor:
    return torch.log(1 - a.exp() + 1e-40)


def log_add_exp(a: Tensor, b: Tensor) -> Tensor:
    """Numerically stable log(exp(a) + exp(b))."""
    m = torch.max(a, b)
    return m + torch.log(torch.exp(a - m) + torch.exp(b - m))


def perm_and_expand(a: Tensor, t: Tensor, x_shape: tuple) -> Tensor:
    """Gather ``a`` at timesteps ``t`` and broadcast to ``x_shape``."""
    if not (a.ndim == 1 and t.shape == (x_shape[0],)):
        raise ValueError(f"dimensionality mismatch: {a.shape}, {t.shape}, {x_shape}")
    out = a.gather(-1, t.to(a.device))
    while len(out.shape) < len(x_shape):
        out = out[..., None]
    return out.expand(x_shape)


def log_categorical(log_x_start: Tensor, log_prob: Tensor) -> Tensor:
    return (log_x_start.exp() * log_prob).sum(dim=1)


def index_to_log_onehot(x: Tensor, num_classes: np.ndarray) -> Tensor:
    onehots = [F.one_hot(x[:, i], int(num_classes[i])) for i in range(len(num_classes))]
    x_onehot = torch.cat(onehots, dim=1)
    return torch.log(x_onehot.float().clamp(min=1e-30))


def log_sub_exp(a: Tensor, b: Tensor, epsilon: float = 1e-10) -> Tensor:
    m = torch.maximum(a, b)
    exp_diff = torch.clamp(torch.exp(a - m) - torch.exp(b - m), min=epsilon)
    log_result = torch.log(exp_diff) + m
    return torch.where(a > b, log_result, torch.full_like(log_result, -float("inf")))


def sliced_logsumexp(x: Tensor, slices: Tensor) -> Tensor:
    lse = torch.logcumsumexp(F.pad(x, [1, 0, 0, 0], value=-float("inf")), dim=-1)
    slice_starts, slice_ends = slices[:-1], slices[1:]
    slice_lse = log_sub_exp(lse[:, slice_ends], lse[:, slice_starts])
    return torch.repeat_interleave(slice_lse, slice_ends - slice_starts, dim=-1)


def cosine_beta_schedule(num_timesteps: int) -> np.ndarray:
    """Cosine schedule (Nichol & Dhariwal, 2021), betas capped at 0.999."""

    def alpha_bar(t: float) -> float:
        return math.cos((t + 0.008) / 1.008 * math.pi / 2) ** 2

    return np.array(
        [
            min(
                1 - alpha_bar((i + 1) / num_timesteps) / alpha_bar(i / num_timesteps),
                0.999,
            )
            for i in range(num_timesteps)
        ]
    )


# --- denoising network (models/modules.py: timestep_embedding, MLP, MLPDiffusion)


class TimeStepEmbedding(nn.Module):
    """Sinusoidal timestep embedding followed by Linear-SiLU-Linear."""

    def __init__(self, dim: int, max_period: int = 10000) -> None:
        super().__init__()
        if dim % 2 != 0:
            raise ValueError(f"embedding dim must be even, got {dim}")
        self.dim = dim
        self.max_period = max_period
        self.fc = nn.Sequential(nn.Linear(dim, dim), nn.SiLU(), nn.Linear(dim, dim))

    def forward(self, timesteps: Tensor) -> Tensor:
        mid = self.dim // 2
        fs = torch.exp(
            -math.log(self.max_period) / mid * torch.arange(mid, dtype=torch.float32)
        ).to(timesteps.device)
        args = timesteps[:, None].float() * fs[None]
        return self.fc(torch.cat([torch.cos(args), torch.sin(args)], dim=-1))


def mlp(n_units_in: int, d_layers: tuple[int, ...], n_units_out: int) -> nn.Sequential:
    """rtdl ``MLP.make_baseline`` without dropout: a Linear-ReLU block per
    entry of ``d_layers``, then a linear head."""
    if not d_layers:
        raise ValueError("d_layers must name at least one hidden layer")
    if len(d_layers) > 2 and len(set(d_layers[1:-1])) != 1:
        raise ValueError(f"middle layers of d_layers must be equal, got {d_layers}")
    layers: list[nn.Module] = []
    width = n_units_in
    for units in d_layers:
        layers += [nn.Linear(width, units), nn.ReLU()]
        width = units
    layers.append(nn.Linear(width, n_units_out))
    return nn.Sequential(*layers)


class DiffusionModel(nn.Module):
    """Denoiser (``MLPDiffusion``): ``mlp(proj(x) + time_emb(t))``."""

    def __init__(self, dim_in: int, dim_t: int, d_layers: tuple[int, ...]) -> None:
        super().__init__()
        self.proj = nn.Linear(dim_in, dim_t)
        self.time_emb = TimeStepEmbedding(dim_t)
        self.model = mlp(dim_t, tuple(d_layers), dim_in)

    def forward(self, x: Tensor, t: Tensor) -> Tensor:
        return self.model(self.proj(x) + self.time_emb(t))


# --- Gaussian-multinomial diffusion (models/gaussian_multinomial_distribution.py)


class GaussianMultinomialDiffusion(nn.Module):
    """Numeric columns first (Gaussian), then categorical codes (multinomial).

    ``num_categorical_features`` holds the number of classes per categorical
    column; ``[0]`` when there are none.
    """

    def __init__(
        self,
        *,
        num_numerical_features: int,
        num_categorical_features: tuple | list,
        d_layers: tuple[int, ...],
        dim_t: int,
        num_timesteps: int = 1000,
        device: torch.device | str = "cpu",
    ) -> None:
        super().__init__()
        device = torch.device(device)
        self.num_numerics = num_numerical_features
        self.num_classes = np.asarray(num_categorical_features)
        self.num_classes_expanded = torch.from_numpy(
            np.concatenate(
                [np.repeat(k, k) for k in num_categorical_features], dtype=np.float32
            )
        ).to(device)
        self.dim_input = self.num_numerics + int(sum(self.num_classes))

        self.slices_for_classes = [np.arange(self.num_classes[0])]
        offsets = np.cumsum(self.num_classes)
        for i in range(1, len(offsets)):
            self.slices_for_classes.append(np.arange(offsets[i - 1], offsets[i]))
        self.offsets = torch.from_numpy(np.append([0], offsets)).to(device).long()

        self.denoise_fn = DiffusionModel(self.dim_input, dim_t, d_layers)
        self.num_timesteps = num_timesteps

        alphas = torch.tensor(
            (1.0 - cosine_beta_schedule(num_timesteps)).astype("float64")
        )
        betas = 1.0 - alphas
        log_alpha = np.log(alphas)
        log_cumprod_alpha = np.cumsum(log_alpha)
        log_1_min_alpha = log_1_min_a(log_alpha)
        log_1_min_cumprod_alpha = log_1_min_a(log_cumprod_alpha)

        alphas_cumprod = np.cumprod(alphas, axis=0)
        alphas_cumprod_prev = torch.tensor(np.append(1.0, alphas_cumprod[:-1]))
        sqrt_alphas_cumprod = np.sqrt(alphas_cumprod)
        sqrt_one_minus_alphas_cumprod = np.sqrt(1.0 - alphas_cumprod)
        sqrt_recip_alphas_cumprod = np.sqrt(1.0 / alphas_cumprod)
        sqrt_recipm1_alphas_cumprod = np.sqrt(1.0 / alphas_cumprod - 1)

        self.posterior_variance = (
            betas * (1.0 - alphas_cumprod_prev) / (1.0 - alphas_cumprod)
        ).to(device)
        self.posterior_mean_coef1 = (
            (betas * np.sqrt(alphas_cumprod_prev) / (1.0 - alphas_cumprod))
            .float()
            .to(device)
        )
        self.posterior_mean_coef2 = (
            (
                (1.0 - alphas_cumprod_prev)
                * np.sqrt(alphas.numpy())
                / (1.0 - alphas_cumprod)
            )
            .float()
            .to(device)
        )

        if (
            max(
                log_add_exp(log_alpha, log_1_min_alpha).abs().sum().item(),
                log_add_exp(log_cumprod_alpha, log_1_min_cumprod_alpha)
                .abs()
                .sum()
                .item(),
                (np.cumsum(log_alpha) - log_cumprod_alpha).abs().sum().item(),
            )
            > 1e-5
        ):
            raise ValueError("Numerical error in log-sum-exp")

        for name, value in (
            ("alphas", alphas),
            ("log_alpha", log_alpha),
            ("log_1_min_alpha", log_1_min_alpha),
            ("log_1_min_cumprod_alpha", log_1_min_cumprod_alpha),
            ("log_cumprod_alpha", log_cumprod_alpha),
            ("alphas_cumprod", alphas_cumprod),
            ("sqrt_alphas_cumprod", sqrt_alphas_cumprod),
            ("sqrt_one_minus_alphas_cumprod", sqrt_one_minus_alphas_cumprod),
            ("sqrt_recip_alphas_cumprod", sqrt_recip_alphas_cumprod),
            ("sqrt_recipm1_alphas_cumprod", sqrt_recipm1_alphas_cumprod),
        ):
            self.register_buffer(name, value.float().to(device))

    # Gaussian part ----------------------------------------------------------

    def gaussian_q_sample(self, x_start: Tensor, t: Tensor, noise: Tensor) -> Tensor:
        return (
            perm_and_expand(self.sqrt_alphas_cumprod, t, x_start.shape) * x_start
            + perm_and_expand(self.sqrt_one_minus_alphas_cumprod, t, x_start.shape)
            * noise
        )

    def gaussian_q_posterior_mean(
        self, x_start: Tensor, x_t: Tensor, t: Tensor
    ) -> Tensor:
        return (
            perm_and_expand(self.posterior_mean_coef1, t, x_t.shape) * x_start
            + perm_and_expand(self.posterior_mean_coef2, t, x_t.shape) * x_t
        )

    def gaussian_p_mean_variance(
        self, model_output: Tensor, x: Tensor, t: Tensor
    ) -> dict:
        model_variance = torch.cat(
            [self.posterior_variance[1].unsqueeze(0), (1.0 - self.alphas)[1:]], dim=0
        )
        model_log_variance = perm_and_expand(torch.log(model_variance), t, x.shape)
        pred_xstart = (
            perm_and_expand(self.sqrt_recip_alphas_cumprod, t, x.shape) * x
            - perm_and_expand(self.sqrt_recipm1_alphas_cumprod, t, x.shape)
            * model_output
        )
        model_mean = self.gaussian_q_posterior_mean(pred_xstart, x, t)
        return {
            "mean": model_mean,
            "log_variance": model_log_variance,
            "pred_xstart": pred_xstart,
        }

    def gaussian_p_sample(self, model_out: Tensor, x: Tensor, t: Tensor) -> Tensor:
        out = self.gaussian_p_mean_variance(model_out, x, t)
        noise = torch.randn_like(x)
        nonzero_mask = (t != 0).float().view(-1, *([1] * (len(x.shape) - 1)))
        return out["mean"] + nonzero_mask * torch.exp(0.5 * out["log_variance"]) * noise

    # Multinomial part -------------------------------------------------------

    def multinomial_kl(self, log_prob1: Tensor, log_prob2: Tensor) -> Tensor:
        return (log_prob1.exp() * (log_prob1 - log_prob2)).sum(dim=1)

    def q_pred_one_timestep(self, log_x_t: Tensor, t: Tensor) -> Tensor:
        log_alpha_t = perm_and_expand(self.log_alpha, t, log_x_t.shape)
        log_1_min_alpha_t = perm_and_expand(self.log_1_min_alpha, t, log_x_t.shape)
        return log_add_exp(
            log_x_t + log_alpha_t,
            log_1_min_alpha_t - torch.log(self.num_classes_expanded + 1e-10),
        )

    def q_pred(self, log_x_start: Tensor, t: Tensor) -> Tensor:
        log_cumprod_alpha_t = perm_and_expand(
            self.log_cumprod_alpha, t, log_x_start.shape
        )
        log_1_min_cumprod_alpha = perm_and_expand(
            self.log_1_min_cumprod_alpha, t, log_x_start.shape
        )
        return log_add_exp(
            log_x_start + log_cumprod_alpha_t,
            log_1_min_cumprod_alpha - torch.log(self.num_classes_expanded + 1e-10),
        )

    def predict_start(self, model_out: Tensor, log_x_t: Tensor) -> Tensor:
        log_pred = torch.empty_like(model_out)
        for ix in self.slices_for_classes:
            log_pred[:, ix] = F.log_softmax(model_out[:, ix], dim=1)
        return log_pred

    def q_posterior(self, log_x_start: Tensor, log_x_t: Tensor, t: Tensor) -> Tensor:
        t_minus_1 = torch.where(t - 1 < 0, torch.zeros_like(t), t - 1)
        log_EV_qxtmin_x0 = self.q_pred(log_x_start, t_minus_1)
        num_axes = (1,) * (len(log_x_start.size()) - 1)
        t_broadcast = t.to(log_x_start.device).view(-1, *num_axes) * torch.ones_like(
            log_x_start
        )
        log_EV_qxtmin_x0 = torch.where(
            t_broadcast == 0, log_x_start, log_EV_qxtmin_x0.to(torch.float32)
        )
        unnormed_logprobs = log_EV_qxtmin_x0 + self.q_pred_one_timestep(log_x_t, t)
        return unnormed_logprobs - sliced_logsumexp(unnormed_logprobs, self.offsets)

    def p_pred(self, model_out: Tensor, log_x: Tensor, t: Tensor) -> Tensor:
        log_x_recon = self.predict_start(model_out, log_x)
        return self.q_posterior(log_x_start=log_x_recon, log_x_t=log_x, t=t)

    def log_sample_categorical(self, logits: Tensor) -> Tensor:
        full_sample = []
        for i in range(len(self.num_classes)):
            one_class_logits = torch.clamp(
                logits[:, self.slices_for_classes[i]], max=50
            )
            uniform = torch.rand_like(one_class_logits)
            gumbel_noise = -torch.log(-torch.log(uniform + 1e-30) + 1e-30)
            full_sample.append(
                (gumbel_noise + one_class_logits).argmax(dim=1).unsqueeze(1)
            )
        return index_to_log_onehot(torch.cat(full_sample, dim=1), self.num_classes)

    def q_sample(self, log_x_start: Tensor, t: Tensor) -> Tensor:
        return self.log_sample_categorical(self.q_pred(log_x_start, t))

    def kl_prior(self, log_x_start: Tensor) -> Tensor:
        ones = torch.ones(log_x_start.size(0), device=log_x_start.device).long()
        log_qxT_prob = self.q_pred(log_x_start, t=(self.num_timesteps - 1) * ones)
        log_half_prob = -torch.log(
            self.num_classes_expanded * torch.ones_like(log_qxT_prob)
        )
        return sum_except_batch(self.multinomial_kl(log_qxT_prob, log_half_prob))

    def compute_Lt(
        self, model_out: Tensor, log_x_start: Tensor, log_x_t: Tensor, t: Tensor
    ) -> Tensor:
        log_true_prob = self.q_posterior(log_x_start=log_x_start, log_x_t=log_x_t, t=t)
        log_model_prob = self.p_pred(model_out, log_x=log_x_t, t=t)
        kl = sum_except_batch(self.multinomial_kl(log_true_prob, log_model_prob))
        decoder_nll = sum_except_batch(-log_categorical(log_x_start, log_model_prob))
        mask = (t == torch.zeros_like(t)).float()
        return mask * decoder_nll + (1.0 - mask) * kl

    # Training and sampling --------------------------------------------------

    def mixed_loss(self, x: Tensor) -> tuple[Tensor, Tensor]:
        """(multinomial loss, Gaussian loss) of a batch, timesteps uniform."""
        b, device = x.shape[0], x.device
        t = torch.randint(0, self.num_timesteps, (b,), device=device).long()
        pt = torch.ones_like(t).float() / self.num_timesteps

        x_num = x[:, : self.num_numerics]
        x_cat = x[:, self.num_numerics :]
        x_num_t, log_x_cat_t = x_num, x_cat
        if x_num.shape[1] > 0:
            noise = torch.randn_like(x_num)
            x_num_t = self.gaussian_q_sample(x_num, t, noise=noise)
        if x_cat.shape[1] > 0:
            log_x_cat = index_to_log_onehot(x_cat.long(), self.num_classes)
            log_x_cat_t = self.q_sample(log_x_start=log_x_cat, t=t)

        model_out = self.denoise_fn(torch.cat([x_num_t, log_x_cat_t], dim=1), t)
        model_out_num = model_out[:, : self.num_numerics]
        model_out_cat = model_out[:, self.num_numerics :]

        loss_multi = torch.zeros((1,)).float()
        loss_gauss = torch.zeros((1,)).float()
        if x_cat.shape[1] > 0:
            kl = self.compute_Lt(model_out_cat, log_x_cat, log_x_cat_t, t)
            loss_multi = (kl / pt + self.kl_prior(log_x_cat)) / len(self.num_classes)
        if x_num.shape[1] > 0:
            loss_gauss = mean_flat((noise - model_out_num) ** 2)
        return loss_multi.mean(), loss_gauss.mean()

    @torch.no_grad()
    def sample(self, num_samples: int) -> Tensor:
        """Ancestral sampling: numeric values in encoded space, then codes."""
        b, device = num_samples, self.log_alpha.device
        z_norm = torch.randn((b, self.num_numerics), device=device)
        has_cat = self.num_classes[0] != 0
        log_z = torch.zeros((b, 0), device=device).float()
        if has_cat:
            log_z = self.log_sample_categorical(
                torch.zeros((b, len(self.num_classes_expanded)), device=device)
            )
        for i in reversed(range(0, self.num_timesteps)):
            t = torch.full((b,), i, device=device, dtype=torch.long)
            model_out = self.denoise_fn(torch.cat([z_norm, log_z], dim=1).float(), t)
            z_norm = self.gaussian_p_sample(
                model_out[:, : self.num_numerics], z_norm, t
            )
            if has_cat:
                log_z = self.log_sample_categorical(
                    self.p_pred(model_out[:, self.num_numerics :], log_x=log_z, t=t)
                )
        z_cat = log_z
        if has_cat:
            z_cat = ohe_to_categories(torch.exp(log_z).round(), self.num_classes)
        return torch.cat([z_norm, z_cat], dim=1).cpu()

    def sample_all(self, num_samples: int, max_batch_size: int = 10_000) -> Tensor:
        """``num_samples`` rows in chunks of at most ``max_batch_size`` (the
        TabSyn configuration's sampling batch)."""
        indices = [*range(0, num_samples, max_batch_size), num_samples]
        samples = []
        for b in np.diff(indices):
            sample = self.sample(int(b))
            if torch.any(sample.isnan()).item():
                raise ValueError("found NaNs in sample")
            samples.append(sample)
        return torch.cat(samples, dim=0)
