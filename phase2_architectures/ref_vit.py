"""
Phase 2 REFERENCE: Vision Transformer (ViT), minimal but complete.
Study it, understand every line, then reproduce from a BLANK file under a timer.

Paper: "An Image is Worth 16x16 Words" (Dosovitskiy et al., 2020).
Pipeline: image -> patch embed -> prepend [CLS] -> + pos embed -> N transformer blocks -> LN -> CLS head.
"""
import math
import torch
import torch.nn as nn


def scaled_dot_product_attention(q, k, v):
    d_k = q.shape[-1]
    attn = (q @ k.transpose(-2, -1) / math.sqrt(d_k)).softmax(dim=-1)
    return attn @ v


class MHA(nn.Module):
    def __init__(self, d, h):
        super().__init__()
        self.h, self.dk = h, d // h
        self.qkv = nn.Linear(d, 3 * d)
        self.proj = nn.Linear(d, d)

    def forward(self, x):
        B, T, D = x.shape
        q, k, v = self.qkv(x).chunk(3, dim=-1)
        sp = lambda t: t.view(B, T, self.h, self.dk).transpose(1, 2)
        o = scaled_dot_product_attention(sp(q), sp(k), sp(v))
        return self.proj(o.transpose(1, 2).reshape(B, T, D))


class Block(nn.Module):
    def __init__(self, d, h, r=4):
        super().__init__()
        self.ln1, self.ln2 = nn.LayerNorm(d), nn.LayerNorm(d)
        self.attn = MHA(d, h)
        self.mlp = nn.Sequential(nn.Linear(d, r * d), nn.GELU(), nn.Linear(r * d, d))

    def forward(self, x):
        x = x + self.attn(self.ln1(x))
        x = x + self.mlp(self.ln2(x))
        return x


class PatchEmbed(nn.Module):
    """Split (B,C,H,W) into patches and linearly embed. A Conv2d with kernel=stride=patch
    is the standard trick: it produces one embedding vector per patch."""
    def __init__(self, img_size=32, patch=4, in_ch=3, d=128):
        super().__init__()
        self.n_patches = (img_size // patch) ** 2
        self.proj = nn.Conv2d(in_ch, d, kernel_size=patch, stride=patch)

    def forward(self, x):
        x = self.proj(x)                 # (B, d, H/p, W/p)
        return x.flatten(2).transpose(1, 2)   # (B, n_patches, d)


class ViT(nn.Module):
    def __init__(self, img_size=32, patch=4, in_ch=3, d=128, depth=6, heads=4, n_classes=10):
        super().__init__()
        self.patch = PatchEmbed(img_size, patch, in_ch, d)
        self.cls = nn.Parameter(torch.zeros(1, 1, d))
        self.pos = nn.Parameter(torch.zeros(1, self.patch.n_patches + 1, d))
        self.blocks = nn.ModuleList([Block(d, heads) for _ in range(depth)])
        self.ln = nn.LayerNorm(d)
        self.head = nn.Linear(d, n_classes)
        nn.init.trunc_normal_(self.pos, std=0.02)
        nn.init.trunc_normal_(self.cls, std=0.02)

    def forward(self, x):
        B = x.shape[0]
        x = self.patch(x)                                  # (B, N, d)
        cls = self.cls.expand(B, -1, -1)                   # (B, 1, d)
        x = torch.cat([cls, x], dim=1) + self.pos          # (B, N+1, d)
        for blk in self.blocks:
            x = blk(x)
        x = self.ln(x)
        return self.head(x[:, 0])                          # CLS token -> logits


if __name__ == "__main__":
    torch.manual_seed(0)
    m = ViT(img_size=32, patch=4, in_ch=3, d=128, depth=4, heads=4, n_classes=10)
    out = m(torch.randn(2, 3, 32, 32))
    assert out.shape == (2, 10), out.shape
    print("ref_vit OK ->", tuple(out.shape))
