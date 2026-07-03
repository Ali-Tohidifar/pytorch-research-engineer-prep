"""Phase 0 - Exercise 02 SOLUTION."""
import torch


def grad_of_quadratic(x_val: float) -> float:
    x = torch.tensor(x_val, requires_grad=True)
    f = 3 * x ** 2 + 2 * x + 1
    f.backward()
    return x.grad.item()


def grad_wrt_vector(w: torch.Tensor, x: torch.Tensor) -> torch.Tensor:
    y = ((w @ x) ** 2).sum()
    y.backward()
    return w.grad.detach().clone()


def manual_sgd_step(w: torch.Tensor, x: torch.Tensor, target: torch.Tensor, lr: float) -> torch.Tensor:
    pred = w * x
    loss = ((pred - target) ** 2).mean()
    loss.backward()
    with torch.no_grad():
        w -= lr * w.grad
    w.grad.zero_()
    return w


def _check():
    assert abs(grad_of_quadratic(2.0) - 14.0) < 1e-4
    w = torch.tensor([1.0, 2.0], requires_grad=True)
    assert torch.allclose(grad_wrt_vector(w, torch.tensor([1.0, 1.0])), torch.tensor([6.0, 6.0]), atol=1e-4)
    w2 = torch.tensor([0.0], requires_grad=True)
    w2 = manual_sgd_step(w2, torch.tensor([1.0]), torch.tensor([1.0]), lr=0.1)
    assert w2.item() > 0 and w2.requires_grad
    print("PASS ex02 (solution)")


if __name__ == "__main__":
    _check()
