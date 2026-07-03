"""Phase 0 - Exercise 01 SOLUTION. Study, then close and retype from blank."""
import torch


def make_grid(n: int) -> torch.Tensor:
    return torch.arange(n * n).reshape(n, n).float()


def normalize_rows(x: torch.Tensor) -> torch.Tensor:
    return x / x.norm(dim=1, keepdim=True)


def pairwise_sq_dist(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    diff = a[:, None, :] - b[None, :, :]      # (N, M, D)
    return (diff ** 2).sum(dim=-1)            # (N, M)


def batched_matmul(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    return torch.bmm(a, b)                    # a @ b also works


def _check():
    g = make_grid(3)
    assert g.shape == (3, 3) and g[2, 1].item() == 7
    r = normalize_rows(torch.randn(5, 4))
    assert torch.allclose(r.norm(dim=1), torch.ones(5), atol=1e-5)
    d = pairwise_sq_dist(torch.zeros(2, 3), torch.ones(4, 3))
    assert torch.allclose(d, torch.full((2, 4), 3.0))
    assert batched_matmul(torch.randn(8, 3, 5), torch.randn(8, 5, 2)).shape == (8, 3, 2)
    print("PASS ex01 (solution)")


if __name__ == "__main__":
    _check()
