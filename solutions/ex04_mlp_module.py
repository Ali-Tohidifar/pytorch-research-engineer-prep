"""Phase 0 - Exercise 04 SOLUTION."""
import torch
import torch.nn as nn
import torch.nn.functional as F


class MLP(nn.Module):
    def __init__(self, in_dim: int, hidden: int, out_dim: int, n_hidden: int = 2):
        super().__init__()
        layers = [nn.Linear(in_dim, hidden), nn.ReLU()]
        for _ in range(n_hidden - 1):
            layers += [nn.Linear(hidden, hidden), nn.ReLU()]
        layers.append(nn.Linear(hidden, out_dim))
        self.net = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


def _check():
    torch.manual_seed(0)
    model = MLP(8, 32, 3, 2)
    assert model(torch.randn(5, 8)).shape == (5, 3)
    X, y = torch.randn(16, 8), torch.randint(0, 3, (16,))
    opt = torch.optim.Adam(model.parameters(), lr=1e-2)
    first = F.cross_entropy(model(X), y).item()
    for _ in range(300):
        opt.zero_grad()
        loss = F.cross_entropy(model(X), y)
        loss.backward()
        opt.step()
    assert loss.item() < 0.1 * first
    print("PASS ex04 (solution)")


if __name__ == "__main__":
    _check()
