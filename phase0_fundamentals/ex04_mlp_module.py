"""
Phase 0 - Exercise 04: Your first nn.Module (no AI).

Build an MLP classifier as a proper nn.Module. This is the skeleton you will
reuse in every paper. Run to self-check shapes + a quick overfit test.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F


class MLP(nn.Module):
    """Input (B, in_dim) -> hidden (relu) -> ... -> logits (B, out_dim).
    Use nn.ModuleList or nn.Sequential for `n_hidden` hidden layers of width `hidden`.
    Remember super().__init__()."""

    def __init__(self, in_dim: int, hidden: int, out_dim: int, n_hidden: int = 2):
        super().__init__()
        # TODO: build layers
        raise NotImplementedError

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # TODO: return logits (B, out_dim)
        raise NotImplementedError


def _check():
    torch.manual_seed(0)
    model = MLP(in_dim=8, hidden=32, out_dim=3, n_hidden=2)
    x = torch.randn(5, 8)
    out = model(x)
    assert out.shape == (5, 3), f"bad output shape {out.shape}"
    # quick overfit on 16 random samples -> loss should drop a lot
    X = torch.randn(16, 8)
    y = torch.randint(0, 3, (16,))
    opt = torch.optim.Adam(model.parameters(), lr=1e-2)
    first = None
    for _ in range(300):
        opt.zero_grad()
        loss = F.cross_entropy(model(X), y)
        loss.backward()
        opt.step()
        first = first or loss.item()
    assert loss.item() < 0.1 * first, f"did not overfit: {first:.3f} -> {loss.item():.3f}"
    print("PASS ex04  (loss %.3f -> %.3f)" % (first, loss.item()))


if __name__ == "__main__":
    _check()
