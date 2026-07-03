"""
Phase 0 - Exercise 01: Tensor basics (no AI, docs only)

Fill each function. Run `python ex01_tensors.py` to self-check.
Goal: stop looking up reshape/broadcast/reduction syntax.
"""
import torch


def make_grid(n: int) -> torch.Tensor:
    """Return a (n, n) float tensor where entry [i, j] == i * n + j.
    Hint: torch.arange + reshape/broadcast. Shape (n, n)."""
    # TODO
    raise NotImplementedError


def normalize_rows(x: torch.Tensor) -> torch.Tensor:
    """L2-normalize each row of x (shape (B, D)) so each row has norm 1.
    Do it manually (no F.normalize): divide by the per-row L2 norm, keepdim."""
    # TODO
    raise NotImplementedError


def pairwise_sq_dist(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    """a: (N, D), b: (M, D). Return (N, M) of squared Euclidean distances.
    Use broadcasting: a[:,None,:] - b[None,:,:] then square-sum over D."""
    # TODO
    raise NotImplementedError


def batched_matmul(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    """a: (B, N, K), b: (B, K, M). Return (B, N, M). Use one operator."""
    # TODO
    raise NotImplementedError


def _check():
    g = make_grid(3)
    assert g.shape == (3, 3) and g[2, 1].item() == 7, "make_grid"
    r = normalize_rows(torch.randn(5, 4))
    assert torch.allclose(r.norm(dim=1), torch.ones(5), atol=1e-5), "normalize_rows"
    d = pairwise_sq_dist(torch.zeros(2, 3), torch.ones(4, 3))
    assert d.shape == (2, 4) and torch.allclose(d, torch.full((2, 4), 3.0)), "pairwise_sq_dist"
    mm = batched_matmul(torch.randn(8, 3, 5), torch.randn(8, 5, 2))
    assert mm.shape == (8, 3, 2), "batched_matmul"
    print("PASS ex01")


if __name__ == "__main__":
    _check()
