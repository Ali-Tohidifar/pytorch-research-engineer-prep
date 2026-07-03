"""
Phase 2 REFERENCE: DDPM training objective (the core, on toy data).
Paper: Ho et al., "Denoising Diffusion Probabilistic Models" (2020).

The part you must be able to write fast:
- Forward (closed form): x_t = sqrt(abar_t) * x0 + sqrt(1 - abar_t) * eps,  eps~N(0,I).
- Train a network eps_theta(x_t, t) to predict the noise eps. Loss = MSE(eps_theta, eps).
- abar_t = prod_{s<=t}(1 - beta_s), with a linear beta schedule.
(Sampling is the reverse loop; the training objective above is what's usually tested.)

Here the "denoiser" is a tiny MLP on a 2D toy distribution + a sinusoidal time embedding.
"""
import math
import torch
import torch.nn as nn
import torch.nn.functional as F


def timestep_embedding(t, dim):
    """t: (B,) long. Returns (B, dim) sinusoidal embedding (as in transformers/DDPM)."""
    half = dim // 2
    freqs = torch.exp(-math.log(10000) * torch.arange(half, device=t.device) / half)
    ang = t[:, None].float() * freqs[None]
    return torch.cat([ang.sin(), ang.cos()], dim=-1)


class Denoiser(nn.Module):
    def __init__(self, data_dim=2, t_dim=64, h=128):
        super().__init__()
        self.t_dim = t_dim
        self.net = nn.Sequential(
            nn.Linear(data_dim + t_dim, h), nn.SiLU(),
            nn.Linear(h, h), nn.SiLU(),
            nn.Linear(h, data_dim),
        )

    def forward(self, x_t, t):
        te = timestep_embedding(t, self.t_dim)
        return self.net(torch.cat([x_t, te], dim=-1))


class DDPM(nn.Module):
    def __init__(self, model, T=200, beta1=1e-4, beta2=0.02):
        super().__init__()
        self.model, self.T = model, T
        betas = torch.linspace(beta1, beta2, T)
        alphas = 1.0 - betas
        self.register_buffer("abar", torch.cumprod(alphas, dim=0))   # (T,)

    def loss(self, x0):
        B = x0.shape[0]
        t = torch.randint(0, self.T, (B,), device=x0.device)
        abar_t = self.abar[t][:, None]                               # (B,1)
        eps = torch.randn_like(x0)
        x_t = abar_t.sqrt() * x0 + (1 - abar_t).sqrt() * eps          # forward diffusion
        eps_pred = self.model(x_t, t)
        return F.mse_loss(eps_pred, eps)


if __name__ == "__main__":
    torch.manual_seed(0)
    # toy target: points on a ring
    th = torch.rand(512) * 2 * math.pi
    x0 = torch.stack([th.cos(), th.sin()], dim=-1)
    ddpm = DDPM(Denoiser(), T=200)
    opt = torch.optim.Adam(ddpm.parameters(), lr=1e-3)
    first = None
    for i in range(300):
        opt.zero_grad(); loss = ddpm.loss(x0); loss.backward(); opt.step()
        first = first if first is not None else loss.item()
    assert loss.item() < first, "DDPM noise-prediction loss should decrease"
    print("ref_ddpm OK  eps-MSE %.4f -> %.4f" % (first, loss.item()))
