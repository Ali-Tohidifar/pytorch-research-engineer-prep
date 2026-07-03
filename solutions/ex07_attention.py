"""Phase 1 - Exercise 07 SOLUTION."""
import math
import torch
import torch.nn as nn
import torch.nn.functional as F


def scaled_dot_product_attention(q, k, v, mask=None):
    d_k = q.shape[-1]
    scores = q @ k.transpose(-2, -1) / math.sqrt(d_k)   # (B,h,T,T)
    if mask is not None:
        scores = scores + mask                          # additive (-inf blocks)
    attn = scores.softmax(dim=-1)
    return attn @ v                                     # (B,h,T,d_k)


class MultiHeadAttention(nn.Module):
    def __init__(self, d_model: int, n_heads: int):
        super().__init__()
        assert d_model % n_heads == 0
        self.h = n_heads
        self.d_k = d_model // n_heads
        self.qkv = nn.Linear(d_model, 3 * d_model)
        self.out = nn.Linear(d_model, d_model)

    def forward(self, x: torch.Tensor, mask=None) -> torch.Tensor:
        B, T, D = x.shape
        qkv = self.qkv(x)                                       # (B,T,3D)
        q, k, v = qkv.chunk(3, dim=-1)                          # each (B,T,D)
        def split(t):
            return t.view(B, T, self.h, self.d_k).transpose(1, 2)   # (B,h,T,d_k)
        q, k, v = split(q), split(k), split(v)
        o = scaled_dot_product_attention(q, k, v, mask)        # (B,h,T,d_k)
        o = o.transpose(1, 2).contiguous().view(B, T, D)       # merge heads
        return self.out(o)


def _check():
    torch.manual_seed(0)
    B, h, T, dk = 2, 4, 5, 8
    out = scaled_dot_product_attention(torch.randn(B, h, T, dk), torch.randn(B, h, T, dk), torch.randn(B, h, T, dk))
    assert out.shape == (B, h, T, dk)
    v = torch.randn(B, h, T, dk)
    o2 = scaled_dot_product_attention(torch.zeros(B, h, T, dk), torch.zeros(B, h, T, dk), v)
    assert torch.allclose(o2, v.mean(dim=2, keepdim=True).expand_as(o2), atol=1e-5)
    mha = MultiHeadAttention(32, 4)
    x = torch.randn(2, 5, 32)
    assert mha(x).shape == (2, 5, 32)
    causal = torch.triu(torch.full((5, 5), float('-inf')), diagonal=1)
    y_full = mha(x, mask=causal)
    x2 = x.clone(); x2[:, -1] += 100.0
    assert torch.allclose(y_full[:, 0], mha(x2, mask=causal)[:, 0], atol=1e-4)
    print("PASS ex07 (solution)")


if __name__ == "__main__":
    _check()
