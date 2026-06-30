---
name: continual-pretraining
description: "Use to inject new domain knowledge from RAW unlabeled text (no instruction pairs): domain-adaptive continual pretraining (CPT). Covers token packing, the general-text replay ratio to bound catastrophic forgetting, learning rate, wall-clock budgeting, and merging the CPT delta back onto an instruct model to keep instruction-following. Trigger: continual / continued pretraining, domain adaptation on a corpus, 'teach the model a domain from documents'."
metadata:
  version: "0.1.0"
  related_skills: [llm-tuning, tuning-methodology, model-merging, parameter-efficient-tuning, llm-evaluation]
---

# Continual pretraining (CPT)  [method-derived]

## Overview
Continue next-token pretraining of a base model on a **domain corpus** (raw text, no labels) to add
knowledge/vocabulary. Then optionally **merge the CPT delta onto the instruct model** so it stays
conversational (chat-vector style).

**Core principle:** CPT adds domain knowledge but erodes general/instruction ability - bound the forgetting with replay and/or a merge back toward the post-trained model.

## When to use
- You have a domain corpus (papers, code, logs, manuals) and want the model to *know* it.
- Data is unlabeled text, not prompt→response (else `supervised-finetuning`).

## Method
- **Packing:** tokenize, join documents with EOS, slice into fixed `block_size` blocks; every token is a
  label (no prompt masking - it's pretraining).
- **Replay (forgetting guard):** mix in a fraction (`replay_ratio` ~0.05-0.2) of general-text blocks
  (e.g. a slice of a web/wiki corpus) so the model doesn't collapse onto the domain.
- **lr:** small - full CPT ~1e-5-2e-5; LoRA CPT ~1e-4. Too high erases base capability fast.
- **Budget:** cap by wall-clock or steps; CPT corpora are often small - several passes, not one rushed epoch.
- **Efficiency:** LoRA/QLoRA CPT fits modest GPUs (`parameter-efficient-tuning`); full CPT gives a cleaner delta to merge.

## Merge back (recommended)
CPT moves the *base*; to keep instruction-following, merge the CPT delta onto the *instruct* sibling:
`merged = instruct + α·(cpt − base)` (task-arithmetic; exclude embed/lm_head). Sweep `α` to trade domain
gain vs general retention. See `model-merging`.

## Measure the dissociation
The result that matters is a **dissociation**: domain metric ↑ (e.g. domain QA / perplexity-on-domain)
while general benchmarks (MMLU/ARC) stay ≈ flat vs the original control. If general perplexity/accuracy
blows up, you forgot too much → lower lr, raise `replay_ratio`, or lower merge `α`. Measure with
`llm-evaluation` + error bars.

## Common mistakes
- No replay and high lr → catastrophic forgetting.
- Reporting domain gain without the general-capability retention check (no dissociation = unproven).
- Merging embed/lm_head from the CPT model (keep them from the anchor).

## Integration
Pairs with `model-merging` (chat-vector merge) and `parameter-efficient-tuning`; measured by
`llm-evaluation`; claims via `tuning-methodology`. [method-derived; the worked example validated the
analogous SFT+merge dissociation pattern.]
