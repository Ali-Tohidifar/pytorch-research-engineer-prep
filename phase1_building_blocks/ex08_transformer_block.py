"""
Phase 1 - Exercise 08: A Transformer encoder block (pre-norm) from scratch (no AI).

Block = x + MHA(LN(x)); then x + MLP(LN(x)). (Pre-norm, the modern default.)
Reuse your MultiHeadAttention from ex07 (copy it in, or import the solution).
"""
import torch
import torch.nn as nn
import torch.nn.functional as F

# For practice, paste your own MHA here. The check falls back to the solution MHA.
MultiHeadAttention = None
try:
    import os
    import sys
    _sol_dir = os.path.join(os.path.dirname(__file__), "..", "solutions")
    sys.path.insert(0, os.path.abspath(_sol_dir))
    from ex07_attention import MultiHeadAttention  # noqa: E402
except Exception:
    pass  # paste your own MHA class above and assign it to MultiHeadAttention


class TransformerBlock(nn.Module):
    """Pre-norm encoder block.
    Components: LayerNorm, MultiHeadAttention, LayerNorm, MLP(d_model->mlp_ratio*d_model->d_model) with GELU, Dropout.
    forward: x = x + attn(ln1(x)); x = x + mlp(ln2(x))."""

    def __init__(self, d_model: int, n_heads: int, mlp_ratio: int = 4, dropout: float = 0.0):
        super().__init__()
        # TODO
        raise NotImplementedError

    def forward(self, x: torch.Tensor, mask=None) -> torch.Tensor:
        # TODO
        raise NotImplementedError


def _check():
    torch.manual_seed(0)
    assert MultiHeadAttention is not None, "Paste your MHA or run from the repo root so solutions import works"
    blk = TransformerBlock(d_model=32, n_heads=4, mlp_ratio=4)
    x = torch.randn(2, 7, 32)
    y = blk(x)
    assert y.shape == (2, 7, 32), f"shape {y.shape}"
    # residual sanity: with zero-initialized output projections the block ~ identity is NOT required,
    # but output should differ from input (it transforms) and gradients should flow.
    y.sum().backward()
    grads = [p.grad is not None for p in blk.parameters()]
    assert all(grads), "some params got no gradient"
    print("PASS ex08")


if __name__ == "__main__":
    _check()
