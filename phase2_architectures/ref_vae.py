"""
Phase 2 REFERENCE: Variational Autoencoder (VAE).
Paper: Kingma & Welling, "Auto-Encoding Variational Bayes" (2013).

Key ideas to be able to explain:
- Encoder outputs mu, logvar of q(z|x). Decoder reconstructs x from z.
- Reparameterization trick: z = mu + sigma * eps, eps~N(0,I)  (keeps it differentiable).
- Loss = reconstruction + KL(q(z|x) || N(0,I)).
  KL for diagonal Gaussian = -0.5 * sum(1 + logvar - mu^2 - exp(logvar)).
"""
import torch
import torch.nn as nn
import torch.nn.functional as F


class VAE(nn.Module):
    def __init__(self, x_dim=784, h=256, z_dim=20):
        super().__init__()
        self.enc = nn.Sequential(nn.Linear(x_dim, h), nn.ReLU())
        self.fc_mu = nn.Linear(h, z_dim)
        self.fc_logvar = nn.Linear(h, z_dim)
        self.dec = nn.Sequential(nn.Linear(z_dim, h), nn.ReLU(), nn.Linear(h, x_dim))

    def encode(self, x):
        h = self.enc(x)
        return self.fc_mu(h), self.fc_logvar(h)

    def reparameterize(self, mu, logvar):
        std = torch.exp(0.5 * logvar)
        eps = torch.randn_like(std)
        return mu + eps * std

    def decode(self, z):
        return self.dec(z)                      # logits; apply sigmoid for [0,1] data

    def forward(self, x):
        mu, logvar = self.encode(x)
        z = self.reparameterize(mu, logvar)
        return self.decode(z), mu, logvar


def vae_loss(x_logits, x, mu, logvar):
    recon = F.binary_cross_entropy_with_logits(x_logits, x, reduction="sum")
    kl = -0.5 * torch.sum(1 + logvar - mu.pow(2) - logvar.exp())
    return (recon + kl) / x.shape[0]            # per-sample


if __name__ == "__main__":
    torch.manual_seed(0)
    m = VAE(x_dim=784, h=256, z_dim=20)
    x = torch.rand(16, 784)                     # in [0,1]
    opt = torch.optim.Adam(m.parameters(), lr=1e-3)
    first = None
    for i in range(200):
        opt.zero_grad()
        xl, mu, lv = m(x)
        loss = vae_loss(xl, x, mu, lv)
        loss.backward(); opt.step()
        first = first if first is not None else loss.item()
    assert loss.item() < first, "VAE loss should decrease"
    print("ref_vae OK  loss %.1f -> %.1f" % (first, loss.item()))
