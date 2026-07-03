"""
THE TEMPLATE TO MEMORIZE. In the real hour, type this from memory in the first ~10
minutes, get a dummy forward pass running, THEN fill in the paper's actual module.
Keeping something runnable end-to-end at all times is how you finish in an hour.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader


# 1) DATA --------------------------------------------------------------------
class DummyData(Dataset):
    """Replace with the paper's data. Random tensors are fine to get the loop running."""
    def __init__(self, n=256, in_dim=16, n_classes=4):
        self.X = torch.randn(n, in_dim)
        self.y = torch.randint(0, n_classes, (n,))

    def __len__(self):
        return self.X.shape[0]

    def __getitem__(self, i):
        return self.X[i], self.y[i]


# 2) MODEL -------------------------------------------------------------------
class Model(nn.Module):
    """Replace the body with the paper's architecture. Keep the forward signature stable."""
    def __init__(self, in_dim=16, hidden=64, out_dim=4):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, hidden), nn.GELU(),
            nn.Linear(hidden, out_dim),
        )

    def forward(self, x):
        return self.net(x)


# 3) TRAIN / EVAL ------------------------------------------------------------
def train(model, loader, epochs=10, lr=1e-3, device="cpu"):
    model.to(device).train()
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    for ep in range(epochs):
        running = 0.0
        for xb, yb in loader:
            xb, yb = xb.to(device), yb.to(device)
            opt.zero_grad()
            loss = F.cross_entropy(model(xb), yb)   # swap for the paper's loss
            loss.backward()
            opt.step()
            running += loss.item()
        print(f"epoch {ep:02d}  loss {running / len(loader):.4f}")


@torch.no_grad()
def evaluate(model, loader, device="cpu"):
    model.eval()
    correct = total = 0
    for xb, yb in loader:
        xb, yb = xb.to(device), yb.to(device)
        correct += (model(xb).argmax(-1) == yb).sum().item()
        total += yb.numel()
    return correct / total


# 4) RUN ---------------------------------------------------------------------
if __name__ == "__main__":
    torch.manual_seed(0)
    loader = DataLoader(DummyData(), batch_size=32, shuffle=True)
    model = Model()
    train(model, loader, epochs=5)
    print("train-set acc:", evaluate(model, loader))
