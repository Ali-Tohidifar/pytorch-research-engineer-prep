# From-Scratch PyTorch Practice for Research Engineer Interviews

A self-contained exercise set for preparing for the classic research-engineer technical round: **implement a research paper/method from scratch in ~1 hour, in PyTorch, with no AI assistance.**

If you know the *concepts* cold but your gap is **raw syntax recall under time pressure without autocomplete**, this plan is for you. It rebuilds PyTorch muscle memory from tensors up to full architectures, then drills it under realistic timed conditions.

---

## The one rule that makes this work

> **No AI, no autocomplete, no copy-paste while practicing.** Disable Copilot / Claude / Cursor autocomplete. Allowed: the official PyTorch docs (https://pytorch.org/docs) and your own `00_pytorch_cheatsheet.md`. That mirrors the real test (full PyTorch API is usually fair game, just no AI).

If you cheat the practice, you cheat the result. The whole point is to make your fingers know `nn.Module`, `forward`, `optimizer.zero_grad()`, broadcasting, and `einsum` without thinking.

---

## How each exercise works

Every `exNN_*.py` file has:
1. A **docstring**: the concept, the task, and the exact tensor shapes expected.
2. A **scaffold** with `# TODO` markers and `raise NotImplementedError`.
3. A **self-checking test harness** under `if __name__ == "__main__":`. Run the file; it tells you `PASS`/`FAIL` with shape and value checks.

Workflow per exercise:
- Read the docstring. Close it.
- Implement from blank, no AI.
- Run it: `python exNN_name.py`.
- Stuck for more than ~10 min? Open `solutions/exNN_name.py`, study it, **close it, retype from memory.**
- Re-run until `PASS`. Then do it again the next day cold.

Phase 2 files are `ref_*.py` (full annotated reference implementations). For these: read, understand, then **reproduce from a blank file** without looking. Reproduction-from-blank is the single most effective drill for this kind of interview.

---

## Folder map

```
├── README.md                     ← this file
├── 00_pytorch_cheatsheet.md      ← syntax muscle-memory reference (memorize it)
├── phase0_fundamentals/          ← tensors → autograd → manual linreg → nn.Module → training loop
├── phase1_building_blocks/       ← CNN, attention, transformer block
├── phase2_architectures/         ← ref impls: ViT, VAE, I-JEPA, DDPM, InfoNCE (study + reproduce)
├── phase3_timed_drills/          ← DRILLS.md (60-min protocol, drill list, rubric) + train_loop_template.py
└── solutions/                    ← worked solutions for phase0 & phase1 exercises
```

Suggested pacing: one phase every 1–2 days, then daily timed drills from `phase3_timed_drills/DRILLS.md` until the syntax stops being the bottleneck.

---

## What "good" looks like in the real hour (the meta-strategy)

1. **First 5 min:** read the paper section, write the *interface* as comments — class names, the `forward` signature, tensor shapes in/out. Plan before code.
2. **Next 10 min:** paste in your memorized `train_loop_template.py` skeleton (dataset → model → loss → loop). Get a dummy random-tensor forward pass running end to end.
3. **Middle 35 min:** fill the actual method (the novel module). Keep it runnable at every step.
4. **Last 10 min:** make the loss actually decrease on toy data; narrate trade-offs out loud (they grade *how you think*).
5. **Always running > fully correct.** A simplified version that trains beats a perfect version that does not run.

Things that win points: clean `nn.Module` structure, correct shapes, sane init, knowing why you chose a loss, saying "I'd normally add X (AMP, LR warmup, EMA target) but I'm prioritizing a working core first."
