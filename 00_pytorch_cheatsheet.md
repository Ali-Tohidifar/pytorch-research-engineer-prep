# PyTorch Muscle-Memory Cheatsheet

Memorize this until you can write it blind. Grouped by what you reach for in a timed build.

## 1. Tensors
```python
import torch

torch.tensor([1., 2.])           # from data
torch.zeros(3, 4); torch.ones(2) # filled
torch.randn(2, 3)                # ~N(0,1)
torch.rand(2, 3)                 # ~U[0,1)
torch.arange(0, 10, 2)           # 0,2,4,6,8
torch.linspace(0, 1, 5)
torch.eye(3)

x.shape            # torch.Size([...])  -> x.shape[0]
x.dtype; x.device
x.to('cuda'); x.float(); x.long()
x.item()           # python scalar from 1-elem tensor
```

## 2. Reshaping / indexing (the stuff you forget)
```python
x.view(2, -1)      # needs contiguous; -1 = infer
x.reshape(2, -1)   # works even if non-contiguous
x.permute(0, 2, 1) # reorder dims
x.transpose(1, 2)  # swap two dims
x.unsqueeze(0)     # add dim at pos 0  -> (1, ...)
x.squeeze(0)       # remove size-1 dim
x.flatten(1)       # flatten dims 1..end
x[:, 0]; x[..., -1]; x[mask]
torch.cat([a, b], dim=1)
torch.stack([a, b], dim=0)   # new dim
x.expand(4, -1)              # broadcast view (no copy)
x.repeat(2, 1)               # actually copies
```

## 3. Math / reductions
```python
x.sum(dim=-1); x.mean(dim=0); x.max(dim=1)   # max returns (values, indices)
x.argmax(dim=-1)
x @ y                # matmul
torch.matmul(a, b); torch.bmm(a, b)          # batched (B,n,m)@(B,m,p)
torch.einsum('bik,bkj->bij', a, b)           # learn this — clarity in attention
x.softmax(dim=-1)
torch.clamp(x, 0, 1)
F.normalize(x, dim=-1)                        # L2 normalize
```

## 4. Broadcasting rule
Align shapes from the right; dims must be equal or one of them 1.
`(B, 1, D) + (1, T, D) -> (B, T, D)`. When in doubt, `unsqueeze` to line up.

## 5. Autograd
```python
x = torch.randn(3, requires_grad=True)
y = (x ** 2).sum()
y.backward()       # populates x.grad
x.grad             # dy/dx

with torch.no_grad():     # eval / manual updates, no graph
    w -= lr * w.grad
x.detach()                # cut from graph
x.grad.zero_()            # clear grads (or optimizer.zero_grad())
```

## 6. nn.Module skeleton (write this in your sleep)
```python
import torch.nn as nn
import torch.nn.functional as F

class Net(nn.Module):
    def __init__(self, d_in, d_h, d_out):
        super().__init__()                  # NEVER forget this line
        self.fc1 = nn.Linear(d_in, d_h)
        self.fc2 = nn.Linear(d_h, d_out)

    def forward(self, x):                   # x: (B, d_in)
        x = F.relu(self.fc1(x))
        return self.fc2(x)                  # (B, d_out)

model = Net(10, 32, 2)
```
Layers you reach for: `nn.Linear`, `nn.Conv2d(cin,cout,k,stride,padding)`, `nn.LayerNorm(d)`, `nn.BatchNorm2d(c)`, `nn.Embedding(n,d)`, `nn.Dropout(p)`, `nn.MultiheadAttention`, `nn.Sequential(...)`, `nn.ModuleList([...])`.
Activations: `F.relu`, `F.gelu`, `F.silu`, `torch.sigmoid`, `torch.tanh`.

## 7. Losses
```python
F.mse_loss(pred, target)
F.cross_entropy(logits, target_idx)      # logits (B,C), target (B,) Long; applies softmax internally
F.binary_cross_entropy_with_logits(logits, target_float)
F.l1_loss; F.smooth_l1_loss
F.cosine_similarity(a, b, dim=-1)
```

## 8. The canonical training loop (the 12 lines you must never look up)
```python
model = Net(...)
opt = torch.optim.Adam(model.parameters(), lr=1e-3)

for epoch in range(epochs):
    for xb, yb in loader:
        opt.zero_grad()                 # 1. clear old grads
        pred = model(xb)                # 2. forward
        loss = F.cross_entropy(pred, yb)# 3. loss
        loss.backward()                 # 4. backprop
        opt.step()                      # 5. update
    print(epoch, loss.item())
```
Eval: `model.eval()` + `with torch.no_grad():`; back to `model.train()` after.

## 9. Data
```python
from torch.utils.data import Dataset, DataLoader, TensorDataset

ds = TensorDataset(X, y)                 # X,y are tensors
loader = DataLoader(ds, batch_size=32, shuffle=True)

class MyDS(Dataset):
    def __init__(self, ...): ...
    def __len__(self): return self.n
    def __getitem__(self, i): return x_i, y_i
```

## 10. Init, EMA, schedulers (advanced, mention even if you skip)
```python
nn.init.kaiming_normal_(layer.weight, nonlinearity='relu')
nn.init.trunc_normal_(p, std=0.02)       # transformers

# EMA target (you NEED this for I-JEPA / BYOL)
for pt, ps in zip(target.parameters(), online.parameters()):
    pt.data.mul_(m).add_(ps.data, alpha=1 - m)   # pt = m*pt + (1-m)*ps

sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
```

## 11. Shapes you confuse under pressure
- `nn.Linear(in, out)`: input `(B, *, in)` -> `(B, *, out)`.
- `nn.Conv2d`: input `(B, Cin, H, W)` -> `(B, Cout, H', W')`, `H'=(H+2p-k)/s + 1`.
- Attention scores: `Q (B,h,T,d) @ K^T (B,h,d,T) -> (B,h,T,T)`, softmax over **last** dim, then `@ V (B,h,T,d)`.
- `cross_entropy`: logits `(B, C)`, target `(B,)` of class indices (NOT one-hot).

## 12. Sanity reflexes
- After every module: print `.shape`. Cheap, saves you.
- Loss not decreasing? check `zero_grad`, LR, that you didn't forget `super().__init__()`, that target dtype is right (`Long` for CE).
- NaNs? LR too high, or log/sqrt of non-positive, or missing normalization.
