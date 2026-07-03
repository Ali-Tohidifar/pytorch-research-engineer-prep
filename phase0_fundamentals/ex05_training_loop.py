"""
Phase 0 - Exercise 05: The full training loop with Dataset/DataLoader + eval (no AI).

This is the end-to-end skeleton you paste in the first 10 minutes of the real test.
Build: a Dataset, a DataLoader, a train() function, an evaluate() function.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader


class ToyData(Dataset):
    """Wrap tensors X (N, D) and y (N,). Implement __len__ and __getitem__."""

    def __init__(self, X, y):
        # TODO store
        raise NotImplementedError

    def __len__(self):
        # TODO
        raise NotImplementedError

    def __getitem__(self, i):
        # TODO return (x_i, y_i)
        raise NotImplementedError


def train(model, loader, epochs=10, lr=1e-2):
    """Standard loop. Return the final-epoch average loss (float)."""
    # TODO: optimizer; for each epoch, for each batch: zero_grad/forward/loss/backward/step
    raise NotImplementedError


@torch.no_grad()
def evaluate(model, loader) -> float:
    """Return classification accuracy in [0,1]. Use model.eval()."""
    # TODO
    raise NotImplementedError


def _check():
    torch.manual_seed(0)
    # two gaussian blobs -> linearly separable-ish
    N = 400
    X = torch.cat([torch.randn(N // 2, 4) + 2, torch.randn(N // 2, 4) - 2])
    y = torch.cat([torch.ones(N // 2), torch.zeros(N // 2)]).long()
    ds = ToyData(X, y)
    loader = DataLoader(ds, batch_size=32, shuffle=True)
    model = nn.Sequential(nn.Linear(4, 16), nn.ReLU(), nn.Linear(16, 2))
    train(model, loader, epochs=15, lr=1e-2)
    acc = evaluate(model, loader)
    assert acc > 0.95, f"accuracy too low: {acc:.3f}"
    print("PASS ex05  (acc %.3f)" % acc)


if __name__ == "__main__":
    _check()
