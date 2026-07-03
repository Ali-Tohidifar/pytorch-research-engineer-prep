"""Phase 0 - Exercise 05 SOLUTION."""
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader


class ToyData(Dataset):
    def __init__(self, X, y):
        self.X, self.y = X, y

    def __len__(self):
        return self.X.shape[0]

    def __getitem__(self, i):
        return self.X[i], self.y[i]


def train(model, loader, epochs=10, lr=1e-2):
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    model.train()
    avg = 0.0
    for _ in range(epochs):
        total, n = 0.0, 0
        for xb, yb in loader:
            opt.zero_grad()
            loss = F.cross_entropy(model(xb), yb)
            loss.backward()
            opt.step()
            total += loss.item() * xb.shape[0]
            n += xb.shape[0]
        avg = total / n
    return avg


@torch.no_grad()
def evaluate(model, loader) -> float:
    model.eval()
    correct, n = 0, 0
    for xb, yb in loader:
        pred = model(xb).argmax(dim=-1)
        correct += (pred == yb).sum().item()
        n += xb.shape[0]
    return correct / n


def _check():
    torch.manual_seed(0)
    N = 400
    X = torch.cat([torch.randn(N // 2, 4) + 2, torch.randn(N // 2, 4) - 2])
    y = torch.cat([torch.ones(N // 2), torch.zeros(N // 2)]).long()
    loader = DataLoader(ToyData(X, y), batch_size=32, shuffle=True)
    model = nn.Sequential(nn.Linear(4, 16), nn.ReLU(), nn.Linear(16, 2))
    train(model, loader, epochs=15, lr=1e-2)
    assert evaluate(model, loader) > 0.95
    print("PASS ex05 (solution)")


if __name__ == "__main__":
    _check()
