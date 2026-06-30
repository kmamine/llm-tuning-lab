---
name: merge-corrected-sft
description: "Use to fine-tune a model on narrow/templated data WITHOUT catastrophic forgetting, via the flagship recipe: iterative SFT where each epoch's checkpoint is compared against merge corrections back toward the original model, and the best (by benchmark) seeds the next epoch. Covers the orchestrator/worker split, per-epoch merge-method comparison, the pick-best decision policy, and checkpoint capping. Trigger: SFT that keeps general capability, distillation with a forgetting guard, or 'merge as a regularizer during training'."
metadata:
  version: "0.1.0"
  related_skills: [llm-tuning, tuning-methodology, supervised-finetuning, model-merging, llm-evaluation, hyperparameter-sweep, experiment-ops]
---

# Merge-corrected iterative SFT  [validated — flagship recipe]

## Overview
Interleave **SFT (gradient learning)** with **model merging (a closed-form correction)** in one loop:
each epoch, SFT one epoch, build merge candidates back toward the original model, benchmark the plain-SFT
checkpoint *and* every merge, and seed the next epoch with whichever scores best.

**Core principle:** merging is an in-training regularizer/corrector against forgetting; let benchmarks decide, each epoch, whether to "recorrect" or "continue".

## When to use
- SFT/distillation on stylistically narrow or templated data (high forgetting/over-memorization risk).
- You want reasoning/skills *added* while general capability (MMLU/ARC) is *preserved*.

### When NOT to use
- A single post-hoc merge is enough → `model-merging`. No forgetting concern → plain `supervised-finetuning`.

## The recipe
```
anchor = original model ;  live = anchor
for epoch k in 1..E:
    sft_k   = SFT(live, data, 1 epoch)                 # supervised-finetuning (multi-GPU)
    for m in merge_methods:                            # model-merging, all anchored on `anchor`
        cand_{k,m} = anchor + f_m(sft_k - anchor)
    score sft_k AND every cand on the benchmark suite  # llm-evaluation (cheap/limited in-loop)
    live = argmax aggregate over {sft_k} u {cands}     # pick_best; ties -> prefer a merge (guard)
    track global best ; prune to <=N checkpoints
final: FULL benchmarks on the original control, final-SFT, and global best
```
Templates: `scripts/orchestrator.py` (single-process driver; shells out to the SFT worker via
`accelerate launch`, runs merge on CPU + eval on the free GPU) and `scripts/recipe.py`
(`decide` / `pick_best` — the decision policy).

## Decision policy (`pick_best`)
Highest aggregate wins; **on ties, a merge beats plain SFT** (bias toward the capability-preserving
correction). NaN/missing eval → treated as worst. Don't flip the tie-bias silently.

## Engineering pattern
- **Orchestrator (single process)** drives the loop; **SFT runs in a subprocess** via `accelerate launch`
  (multi-GPU) so the orchestration stays free of rank-guards. Merge = CPU; eval = one free GPU.
- **Checkpoint cap:** keep ≤N dirs; prune oldest, but never the current `live` or the global `best`.
- **Tracking:** log every candidate per epoch (params + per-benchmark + aggregate) — see `experiment-ops`.

## What the worked example found  [validated]
- The merge correction mattered **mostly at epoch 1** (right after the instruct→SFT jump); afterwards plain
  SFT won. **When** you merge matters more than **which** method.
- Trim-based merges (**TIES/DARE-TIES**) were the best corrections; SLERP weakest.
- The recipe preserved MMLU while improving GSM8K; gains beyond ~2σ require care (see `tuning-methodology`).

## Common mistakes
- Using noisy in-loop (`limit`ed) scores as the *final* result — they only drive the per-epoch decision.
- Re-merging against a moving anchor: keep the **original** model fixed as the merge anchor across epochs.
- Forgetting the original-model control in the final table.

## Integration
Composes `supervised-finetuning` + `model-merging` + `llm-evaluation`; sweep α/lr with
`hyperparameter-sweep`; track/publish/report with `experiment-ops`; claims via `tuning-methodology`.
