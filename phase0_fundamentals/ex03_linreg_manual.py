"""
Phase 0 - Exercise 03: Linear regression with a MANUAL training loop (no AI).

No nn.Module, no optimizer. Just tensors + autograd. This cements what
optimizer.step() actually does. Run to self-check.
"""
import torch


def fit_linear(X: torch.Tensor, y: torch.Tensor, lr: float = 0.05, steps: int = 500):
    """X: (N, D), y: (N,). Fit y ~= X @ w + b by gradient descent.
    Return (w, b) as detached tensors of shape (D,) and ().
    Requirements:
      - init w = zeros(D, requires_grad=True), b = zeros((), requires_grad=True)
      - loop: pred = X @ w + b; loss = mse; loss.backward()
      - update w, b in-place under no_grad(); zero grads each step
    """
    # TODO
    raise NotImplementedError


def _check():
    torch.manual_seed(0)
    N, D = 256, 3
    X = torch.randn(N, D)
    true_w = torch.tensor([2.0, -1.0, 0.5])
    true_b = 0.7
    y = X @ true_w + true_b + 0.01 * torch.randn(N)
    w, b = fit_linear(X, y)
    assert torch.allclose(w, true_w, atol=0.1), f"w off: {w}"
    assert abs(b.item() - true_b) < 0.1, f"b off: {b}"
    print("PASS ex03  (recovered w=%s b=%.3f)" % (w.tolist(), b.item()))


if __name__ == "__main__":
    _check()
