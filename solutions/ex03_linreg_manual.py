"""Phase 0 - Exercise 03 SOLUTION."""
import torch


def fit_linear(X: torch.Tensor, y: torch.Tensor, lr: float = 0.05, steps: int = 500):
    D = X.shape[1]
    w = torch.zeros(D, requires_grad=True)
    b = torch.zeros((), requires_grad=True)
    for _ in range(steps):
        pred = X @ w + b
        loss = ((pred - y) ** 2).mean()
        loss.backward()
        with torch.no_grad():
            w -= lr * w.grad
            b -= lr * b.grad
        w.grad.zero_()
        b.grad.zero_()
    return w.detach(), b.detach()


def _check():
    torch.manual_seed(0)
    X = torch.randn(256, 3)
    true_w = torch.tensor([2.0, -1.0, 0.5])
    y = X @ true_w + 0.7 + 0.01 * torch.randn(256)
    w, b = fit_linear(X, y)
    assert torch.allclose(w, true_w, atol=0.1) and abs(b.item() - 0.7) < 0.1
    print("PASS ex03 (solution)")


if __name__ == "__main__":
    _check()
