"""
Phase 1 - Exercise 07: Attention from scratch (no AI). THE most-tested block.

Implement scaled dot-product attention, then multi-head attention as an nn.Module.
Know this cold: scores = QK^T / sqrt(d_k); softmax over the KEY axis; then @ V.
"""
import math
import torch
import torch.nn as nn
import torch.nn.functional as F


def scaled_dot_product_attention(q, k, v, mask=None):
    """q,k,v: (B, h, T, d_k). mask: (T, T) or broadcastable, with True=KEEP or
    an additive float mask (use -inf for blocked). Return (B, h, T, d_k).
    Steps: scores (B,h,T,T) = q @ k^T / sqrt(d_k); optional mask; softmax(-1); @ v."""
    # TODO
    raise NotImplementedError


class MultiHeadAttention(nn.Module):
    """d_model split into n_heads. Project x->Q,K,V, reshape to heads, attend, merge, out-proj.
    Use a single nn.Linear(d_model, 3*d_model) or three linears. Then nn.Linear(d_model, d_model)."""

    def __init__(self, d_model: int, n_heads: int):
        super().__init__()
        assert d_model % n_heads == 0
        # TODO: store n_heads, d_k; define qkv proj and out proj
        raise NotImplementedError

    def forward(self, x: torch.Tensor, mask=None) -> torch.Tensor:
        # x: (B, T, d_model) -> (B, T, d_model)
        # TODO: project, reshape to (B, h, T, d_k), call SDPA, merge heads, out-proj
        raise NotImplementedError


def _check():
    torch.manual_seed(0)
    B, h, T, dk = 2, 4, 5, 8
    q = torch.randn(B, h, T, dk)
    out = scaled_dot_product_attention(q, q, q)
    assert out.shape == (B, h, T, dk), f"SDPA shape {out.shape}"
    # attention rows must be a convex combo: feeding identical V rows returns that row
    v = torch.randn(B, h, T, dk)
    o2 = scaled_dot_product_attention(torch.zeros(B, h, T, dk), torch.zeros(B, h, T, dk), v)
    # zero scores -> uniform softmax -> output = mean of v over T
    assert torch.allclose(o2, v.mean(dim=2, keepdim=True).expand_as(o2), atol=1e-5), "uniform-attn check"

    mha = MultiHeadAttention(d_model=32, n_heads=4)
    x = torch.randn(2, 5, 32)
    y = mha(x)
    assert y.shape == (2, 5, 32), f"MHA shape {y.shape}"
    # causal mask test: output at t must not depend on tokens > t
    causal = torch.triu(torch.full((5, 5), float('-inf')), diagonal=1)
    y_full = mha(x, mask=causal)
    x2 = x.clone(); x2[:, -1] += 100.0      # perturb last token
    y_pert = mha(x2, mask=causal)
    assert torch.allclose(y_full[:, 0], y_pert[:, 0], atol=1e-4), "causal mask leaked future info"
    print("PASS ex07")


if __name__ == "__main__":
    _check()
