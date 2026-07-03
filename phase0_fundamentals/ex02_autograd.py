"""
Phase 0 - Exercise 02: Autograd (no AI, docs only)

Understand the graph: requires_grad, backward, .grad, no_grad, detach.
Run `python ex02_autograd.py` to self-check.
"""
import torch


def grad_of_quadratic(x_val: float) -> float:
    """f(x) = 3x^2 + 2x + 1. Return df/dx at x_val using autograd (not by hand).
    Steps: make x a leaf tensor with requires_grad=True, build f, backward, read x.grad."""
    # TODO
    raise NotImplementedError


def grad_wrt_vector(w: torch.Tensor, x: torch.Tensor) -> torch.Tensor:
    """Scalar y = sum((w @ x)^2) where w:(D,) x:(D,). Return dy/dw (shape (D,)).
    w must require grad. Return w.grad (detached)."""
    # TODO
    raise NotImplementedError


def manual_sgd_step(w: torch.Tensor, x: torch.Tensor, target: torch.Tensor, lr: float) -> torch.Tensor:
    """One SGD step minimizing mse between (w*x) and target.
    Compute loss, backward, then update w IN-PLACE under torch.no_grad(),
    zero its grad, and return the updated w (still a leaf with requires_grad)."""
    # TODO
    raise NotImplementedError


def _check():
    assert abs(grad_of_quadratic(2.0) - 14.0) < 1e-4, "grad_of_quadratic (should be 6x+2=14)"
    w = torch.tensor([1.0, 2.0], requires_grad=True)
    g = grad_wrt_vector(w, torch.tensor([1.0, 1.0]))
    # y = (w0+w1)^2 = 9; dy/dw = 2*(w0+w1) = 6 for each
    assert torch.allclose(g, torch.tensor([6.0, 6.0]), atol=1e-4), "grad_wrt_vector"
    w2 = torch.tensor([0.0], requires_grad=True)
    w2 = manual_sgd_step(w2, torch.tensor([1.0]), torch.tensor([1.0]), lr=0.1)
    assert w2.item() > 0, "manual_sgd_step should move w toward target"
    assert w2.requires_grad, "w must remain a trainable leaf"
    print("PASS ex02")


if __name__ == "__main__":
    _check()
