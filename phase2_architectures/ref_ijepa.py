"""
Phase 2 REFERENCE: a minimal I-JEPA.
Paper: Assran et al., "Self-Supervised Learning from Images with a Joint-Embedding
Predictive Architecture" (I-JEPA, 2023).

The whole idea in one breath:
  - Encode an image into patch tokens.
  - A CONTEXT encoder sees only the visible (context) patches.
  - A TARGET encoder (an EMA copy, no gradients) encodes the full image; we read off
    the representations at the masked TARGET positions.
  - A PREDICTOR takes the context tokens plus learnable mask tokens (placed at the
    target positions, with their positional embeddings) and predicts the target reps.
  - Loss = MSE in LATENT space between prediction and stop-grad(target reps).
  - No pixel reconstruction, no negatives, no contrastive loss. Predict representations.

Things interviewers love you to say:
  * "Targets come from an EMA teacher with stop-gradient, which prevents collapse."
  * "Prediction is in latent space, not pixel space; that's the JEPA distinction from MAE."
"""
import copy
import math
import torch
import torch.nn as nn


# ---- small transformer encoder (reused for context/target/predictor) ----
def sdpa(q, k, v):
    return ((q @ k.transpose(-2, -1)) / math.sqrt(q.shape[-1])).softmax(-1) @ v


class MHA(nn.Module):
    def __init__(self, d, h):
        super().__init__()
        self.h, self.dk = h, d // h
        self.qkv = nn.Linear(d, 3 * d); self.proj = nn.Linear(d, d)

    def forward(self, x):
        B, T, D = x.shape
        q, k, v = self.qkv(x).chunk(3, -1)
        sp = lambda t: t.view(B, T, self.h, self.dk).transpose(1, 2)
        return self.proj(sdpa(sp(q), sp(k), sp(v)).transpose(1, 2).reshape(B, T, D))


class Block(nn.Module):
    def __init__(self, d, h, r=4):
        super().__init__()
        self.ln1, self.ln2 = nn.LayerNorm(d), nn.LayerNorm(d)
        self.attn = MHA(d, h)
        self.mlp = nn.Sequential(nn.Linear(d, r * d), nn.GELU(), nn.Linear(r * d, d))

    def forward(self, x):
        x = x + self.attn(self.ln1(x)); x = x + self.mlp(self.ln2(x)); return x


class Encoder(nn.Module):
    def __init__(self, d, depth, heads):
        super().__init__()
        self.blocks = nn.ModuleList([Block(d, heads) for _ in range(depth)])
        self.ln = nn.LayerNorm(d)

    def forward(self, x):                 # x: (B, T, d) already token+pos embedded
        for b in self.blocks:
            x = b(x)
        return self.ln(x)


class IJEPA(nn.Module):
    def __init__(self, n_patches=64, d=128, depth=4, heads=4, pred_depth=2, ema=0.996):
        super().__init__()
        self.n_patches, self.d, self.ema = n_patches, d, ema
        self.patch_embed = nn.Linear(d, d)           # assume patches pre-flattened to d (toy)
        self.pos = nn.Parameter(torch.zeros(1, n_patches, d))
        nn.init.trunc_normal_(self.pos, std=0.02)

        self.context_encoder = Encoder(d, depth, heads)
        self.target_encoder = copy.deepcopy(self.context_encoder)
        for p in self.target_encoder.parameters():   # EMA teacher: no gradient
            p.requires_grad_(False)

        self.predictor = Encoder(d, pred_depth, heads)
        self.mask_token = nn.Parameter(torch.zeros(1, 1, d))
        nn.init.trunc_normal_(self.mask_token, std=0.02)

    @torch.no_grad()
    def update_target(self):
        for pt, ps in zip(self.target_encoder.parameters(), self.context_encoder.parameters()):
            pt.data.mul_(self.ema).add_(ps.data, alpha=1 - self.ema)

    def forward(self, patches, ctx_idx, tgt_idx):
        """patches: (B, N, d). ctx_idx/tgt_idx: LongTensor of patch indices (shared across batch for simplicity)."""
        B = patches.shape[0]
        tokens = self.patch_embed(patches) + self.pos          # (B, N, d)

        # ---- targets: full-image EMA encoding, read at target positions, stop-grad ----
        with torch.no_grad():
            full = self.target_encoder(tokens)                 # (B, N, d)
            target = full[:, tgt_idx]                          # (B, n_tgt, d)

        # ---- context: encode only visible patches ----
        ctx = self.context_encoder(tokens[:, ctx_idx])         # (B, n_ctx, d)

        # ---- predictor: context tokens + mask tokens carrying target positions ----
        mask = self.mask_token.expand(B, tgt_idx.numel(), -1) + self.pos[:, tgt_idx]
        pred_in = torch.cat([ctx, mask], dim=1)                # (B, n_ctx+n_tgt, d)
        pred_out = self.predictor(pred_in)
        pred = pred_out[:, -tgt_idx.numel():]                  # predictions at target slots

        loss = nn.functional.mse_loss(pred, target)            # latent-space MSE
        return loss


if __name__ == "__main__":
    torch.manual_seed(0)
    N, d = 64, 128
    model = IJEPA(n_patches=N, d=d, depth=3, heads=4, pred_depth=2)
    patches = torch.randn(8, N, d)
    perm = torch.randperm(N)
    ctx_idx, tgt_idx = perm[:48], perm[48:]                    # 48 context, 16 target
    opt = torch.optim.Adam([p for p in model.parameters() if p.requires_grad], lr=1e-3)
    first = None
    for step in range(150):
        opt.zero_grad()
        loss = model(patches, ctx_idx, tgt_idx)
        loss.backward(); opt.step()
        model.update_target()
        first = first if first is not None else loss.item()
    assert loss.item() < first, "I-JEPA latent loss should decrease"
    print("ref_ijepa OK  latent MSE %.4f -> %.4f" % (first, loss.item()))
