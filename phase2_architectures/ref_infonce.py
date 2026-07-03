"""
Phase 2 REFERENCE: InfoNCE / SimCLR contrastive loss.
Papers: Oord et al. (CPC, 2018); Chen et al. (SimCLR, 2020).

Why it's here: contrastive SSL is the foil to JEPA. Be ready to compare them:
- Contrastive: pull augmentations of the same image together, push others apart;
  needs negatives (or large batches) and risks shortcut/collapse without them.
- JEPA: predicts target-encoder representations from context; no negatives, uses EMA
  + stop-grad to avoid collapse. Often cheaper and more semantic.

Implement the NT-Xent loss given two views (N images each) and a projection head.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F


def nt_xent(z1, z2, temperature=0.5):
    """z1, z2: (N, d) embeddings of the two augmented views (same order = positive pairs).
    Returns scalar InfoNCE loss over the 2N batch."""
    N = z1.shape[0]
    z = F.normalize(torch.cat([z1, z2], dim=0), dim=1)      # (2N, d)
    sim = z @ z.t() / temperature                            # (2N, 2N) cosine sims
    sim.fill_diagonal_(float("-inf"))                        # remove self-similarity
    targets = torch.arange(2 * N, device=z.device)
    targets = (targets + N) % (2 * N)                        # positive of i is i+N (mod 2N)
    return F.cross_entropy(sim, targets)


class ProjHead(nn.Module):
    def __init__(self, d_in=128, d_h=128, d_out=64):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(d_in, d_h), nn.ReLU(), nn.Linear(d_h, d_out))

    def forward(self, x):
        return self.net(x)


if __name__ == "__main__":
    torch.manual_seed(0)
    N, d = 32, 128
    # Toy: N "images" each with two noisy views. A good model maps the two views close.
    base = torch.randn(N, d)
    view1 = base + 0.05 * torch.randn(N, d)
    view2 = base + 0.05 * torch.randn(N, d)
    head = ProjHead(d_in=d, d_h=128, d_out=64)
    opt = torch.optim.Adam(head.parameters(), lr=1e-3)
    first = None
    for i in range(300):
        opt.zero_grad()
        loss = nt_xent(head(view1), head(view2), temperature=0.5)
        loss.backward(); opt.step()
        first = first if first is not None else loss.item()
    assert loss.item() < first, "InfoNCE loss should decrease"
    print("ref_infonce OK  NT-Xent %.4f -> %.4f" % (first, loss.item()))
