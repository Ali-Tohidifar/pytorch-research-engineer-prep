"""
Phase 1 - Exercise 06: A small CNN classifier from scratch (no AI).

Conv -> BN -> ReLU -> pool blocks, then a classifier head. Cement Conv2d shape math.
Input images are (B, 1, 28, 28) (MNIST-like). Output logits (B, n_classes).
"""
import torch
import torch.nn as nn
import torch.nn.functional as F


class SmallCNN(nn.Module):
    """Two conv blocks then global average pool then linear.
    Block = Conv2d(k=3, padding=1) -> BatchNorm2d -> ReLU -> MaxPool2d(2).
    channels: 1 -> 16 -> 32. After two pools 28x28 -> 7x7.
    Use adaptive avg pool to (1,1) then flatten then Linear(32, n_classes)."""

    def __init__(self, n_classes: int = 10):
        super().__init__()
        # TODO
        raise NotImplementedError

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # TODO -> (B, n_classes)
        raise NotImplementedError


def _check():
    torch.manual_seed(0)
    model = SmallCNN(n_classes=10)
    x = torch.randn(4, 1, 28, 28)
    out = model(x)
    assert out.shape == (4, 10), f"bad shape {out.shape}"
    # overfit 8 images
    X = torch.randn(8, 1, 28, 28)
    y = torch.randint(0, 10, (8,))
    opt = torch.optim.Adam(model.parameters(), lr=1e-2)
    first = F.cross_entropy(model(X), y).item()
    for _ in range(200):
        opt.zero_grad(); loss = F.cross_entropy(model(X), y); loss.backward(); opt.step()
    assert loss.item() < 0.2 * first, f"no overfit {first:.3f}->{loss.item():.3f}"
    print("PASS ex06  (loss %.3f -> %.3f)" % (first, loss.item()))


if __name__ == "__main__":
    _check()
