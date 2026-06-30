---
name: model-merging
description: "Use to combine model checkpoints in weight space (no training data needed): task-arithmetic/linear soup, TIES, DARE (linear/ties), SLERP, breadcrumbs, DELLA. Covers when each method applies (single fine-tune vs multiple), the task-vector formulation, excluding embeddings/lm_head, seeded determinism, and the mergekit alternative. Trigger: merge / soup / combine / interpolate model weights, or recover capability lost during fine-tuning."
metadata:
  version: "0.1.0"
  related_skills: [llm-tuning, tuning-methodology, merge-corrected-sft, supervised-finetuning, llm-evaluation]
---

# Model merging  [validated]

## Overview
Combine checkpoints by arithmetic on their weights - no data, no gradients, near-instant. Work on the
**task vector** `δ = finetuned − anchor` per tensor; the merged model is `anchor + f(δ)`.

**Core principle:** merging is a closed-form correction/combination in weight space; pick the method by how many fine-tunes you have and how much interference there is.

## When to use
- Recover general capability lost during fine-tuning (soup back toward the original/instruct model).
- Combine several fine-tunes (different data/skills) into one.
- As the per-epoch correction in `merge-corrected-sft`.

## The methods (pure PyTorch - template `scripts/merge_methods.py`, `merge_state_dicts`)
With one fine-tune + an anchor (`δ = sft − anchor`):
| method | f(δ) | knob |
|---|---|---|
| **linear** (task-arithmetic / soup / WiSE-FT) | `anchor + α·δ` | α |
| **ties** | trim δ to top-`density` by magnitude, then add | density |
| **dare_linear** | randomly drop `drop_p` of δ, rescale 1/(1−p), add | drop_p |
| **dare_ties** | DARE-drop then trim then add | drop_p, density |
| **slerp** | spherical interpolation anchor↔sft | t |
| **breadcrumbs** | keep δ's middle magnitude band (drop top-γ outliers + small) | density, γ |
| **della** | magnitude-ranked probabilistic drop + rescale | drop_p, ε |

**Always exclude** `embed_tokens` / `lm_head` (and `wte`/`wpe`) - merging them degrades quality; keep them
from the anchor. Seed any randomized method (DARE/DELLA) for reproducibility.

## When each applies
- **Single fine-tune + anchor (most common):** the multi-model *sign-election* of TIES/DARE is degenerate,
  so they reduce to *trim*/*drop* variants of task-arithmetic. linear/ties/dare/breadcrumbs/della/slerp all
  apply and behave differently - **compare them** (don't assume).  [validated: TIES/DARE-TIES led; SLERP weakest]
- **Multiple fine-tunes:** TIES/DARE sign-election, `model_stock`, multi-SLERP become meaningful - use
  `mergekit` (it implements these robustly) rather than hand-rolling.

## Picking the knob
- **α (linear/ties/dare):** `α<1` pulls toward the anchor (forgetting guard); `α=1` ≈ the fine-tune.
- **density (ties/breadcrumbs):** ~0.5-0.9 kept. **drop_p (dare/della):** ~0.5. **slerp t:** 0.3-0.7.
- Sweep with `hyperparameter-sweep`; judge with `llm-evaluation` (full eval + error bars).

## CLI / usage
`python scripts/merge_methods.py --instruct <anchor> --sft <ckpt-or-adapter> --method ties --alpha 0.5 --out <dir>`
(LoRA adapters are folded to full weights first). The merged model keeps the anchor's tokenizer/chat template.

## Common mistakes
- Merging `embed_tokens`/`lm_head`. Don't.
- Assuming `α=1` is "the merge" when the anchor is the fine-tune's own base (then it's just the fine-tune).
- Hand-rolling multi-model TIES - use mergekit for ≥2 fine-tunes.
- Reporting a merge "win" from a noisy `limit`ed eval - see `tuning-methodology`.

## Integration
Core of `merge-corrected-sft`; consumes `supervised-finetuning` checkpoints; measured by `llm-evaluation`.
