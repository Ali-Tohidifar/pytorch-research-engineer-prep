"""Phase 1 - Exercise 06 SOLUTION."""
import torch
import torch.nn as nn
import torch.nn.functional as F


class SmallCNN(nn.Module):
    def __init__(self, n_classes: int = 10):
        super().__init__()
        def block(cin, cout):
            return nn.Sequential(
                nn.Conv2d(cin, cout, kernel_size=3, padding=1),
                nn.BatchNorm2d(cout),
                nn.ReLU(),
                nn.MaxPool2d(2),
            )
        self.features = nn.Sequential(block(1, 16), block(16, 32))
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.head = nn.Linear(32, n_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.features(x)          # (B, 32, 7, 7)
        x = self.pool(x).flatten(1)   # (B, 32)
        return self.head(x)


def _check():
    torch.manual_seed(0)
    model = SmallCNN(10)
    assert model(torch.randn(4, 1, 28, 28)).shape == (4, 10)
    X, y = torch.randn(8, 1, 28, 28), torch.randint(0, 10, (8,))
    opt = torch.optim.Adam(model.parameters(), lr=1e-2)
    first = F.cross_entropy(model(X), y).item()
    for _ in range(200):
        opt.zero_grad(); loss = F.cross_entropy(model(X), y); loss.backward(); opt.step()
    assert loss.item() < 0.2 * first
    print("PASS ex06 (solution)")


if __name__ == "__main__":
    _check()
