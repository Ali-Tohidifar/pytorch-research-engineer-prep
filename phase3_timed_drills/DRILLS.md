# Phase 3 — Timed Paper-Implementation Drills

This is the real-conditions phase. **60-minute timer. No AI. No autocomplete.** Docs + your cheatsheet only. A friend (or a random picker) chooses one drill you have not pre-built. Grade yourself with the rubric.

## The 60-minute protocol (run it every single time)
1. **0-5 min — Plan, don't code.** Write, as comments: class names, `forward(self, ...)` signatures, and the in/out **tensor shapes** of each component. Identify the *one novel module* the paper adds vs a standard backbone.
2. **5-15 min — Skeleton.** Type `train_loop_template.py` from memory. Get a dummy random-tensor forward pass running end to end. Print shapes.
3. **15-50 min — The method.** Implement the novel module. Run after every small piece. Never go more than ~5 min without executing something.
4. **50-60 min — Make it learn.** Confirm loss decreases on toy data. Say out loud what you'd add with more time (AMP, LR warmup/cosine, EMA, grad clip, real data aug).

> Golden rule: **a simplified version that runs and trains beats a "complete" version that doesn't run.** Degrade scope deliberately, announce it ("I'll use a 2-layer encoder and toy data to prove the mechanism").

## Drill list (roughly easy → hard; tiers map to your phases)

### Tier A — warm-ups (target: 25-35 min)
1. MLP classifier + full training loop on synthetic blobs. (= ex04/ex05)
2. Small CNN on MNIST-shaped random data, overfit a batch. (= ex06)
3. Scaled dot-product + multi-head attention, with a causal mask test. (= ex07)
4. Logistic regression / linear probe on frozen random features.

### Tier B — core architectures (target: 45-60 min)
5. **Transformer encoder block** (pre-norm) and stack N of them. (= ex08)
6. **ViT** forward pass: patch embed → CLS → pos → blocks → head. (= ref_vit)
7. **VAE**: encoder, reparam trick, decoder, ELBO loss; show loss decreasing. (= ref_vae)
8. **DDPM training objective**: closed-form forward diffusion + noise-prediction MSE. (= ref_ddpm)
9. **InfoNCE / NT-Xent** loss + projection head; two-view toy. (= ref_infonce)
10. **MAE**: random-mask patches, encode visible, decode to pixels, loss on masked only.

### Tier C — world-model / JEPA-flavored (target: full hour)
11. **I-JEPA**: context encoder, EMA target encoder (stop-grad), predictor, latent-MSE. (= ref_ijepa) — **practice this until you can do it from blank in <45 min.**
12. **Latent action model (toy)**: given (z_t, z_{t+1}) latents, learn an inverse model that predicts the action embedding a_t, and a forward model z_{t+1} ≈ f(z_t, a_t).
13. **Next-latent prediction / tiny world model**: encode frames to latents, train a recurrent or transformer predictor for z_{t+1} from z_{<=t}; MSE in latent space.
14. **BYOL** (contrastive-free): online + EMA target, predictor, cosine loss; contrast with I-JEPA aloud.

## Self-grading rubric (score each 0-2, aim for 9+/12)
| Criterion | 0 | 1 | 2 |
|-----------|---|---|---|
| Runs end-to-end | crashes | runs forward only | trains, loss drops |
| Correct shapes | several wrong | minor fixes needed | all correct first try |
| Right core mechanism | missing/wrong | partial | faithful to paper |
| Clean `nn.Module` structure | monolithic | okay | idiomatic, reusable |
| Reasoned tradeoffs aloud | silent | some | clear, prioritized |
| Time management | unfinished core | finished late | core done with time to spare |

## Tracking
Log each attempt: `date | drill # | minutes to running fwd | minutes to loss-decreasing | rubric /12 | what tripped me up`. After 8-10 attempts the syntax stops being the bottleneck — which is the entire goal.

## A question worth asking them before the round
"Will the implementation be in the representation-learning / world-model area, or a general ML paper?" Reasonable to ask, signals planning, and lets you weight Tier C.
