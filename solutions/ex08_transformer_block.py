"""Phase 1 - Exercise 08 SOLUTION.
Run from the repo root: `python -m solutions.ex08_transformer_block`
or just `python solutions/ex08_transformer_block.py` (path shim below handles both)."""
import os
import sys
import torch
import torch.nn as nn

sys.path.insert(0, os.path.dirname(__file__))  # so ex07_attention is importable directly
from ex07_attention import MultiHeadAttention


class TransformerBlock(nn.Module):
    def __init__(self, d_model: int, n_heads: int, mlp_ratio: int = 4, dropout: float = 0.0):
        super().__init__()
        self.ln1 = nn.LayerNorm(d_model)
        self.attn = MultiHeadAttention(d_model, n_heads)
        self.ln2 = nn.LayerNorm(d_model)
        self.mlp = nn.Sequential(
            nn.Linear(d_model, mlp_ratio * d_model),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(mlp_ratio * d_model, d_model),
            nn.Dropout(dropout),
        )

    def forward(self, x: torch.Tensor, mask=None) -> torch.Tensor:
        x = x + self.attn(self.ln1(x), mask=mask)
        x = x + self.mlp(self.ln2(x))
        return x


def _check():
    torch.manual_seed(0)
    blk = TransformerBlock(32, 4, 4)
    x = torch.randn(2, 7, 32)
    y = blk(x)
    assert y.shape == (2, 7, 32)
    y.sum().backward()
    assert all(p.grad is not None for p in blk.parameters())
    print("PASS ex08 (solution)")


if __name__ == "__main__":
    _check()
