---
name: supervised-finetuning
description: "Use to supervised-fine-tune (SFT) a causal LM on chat/instruction or distillation data (prompt->response, or teacher outputs). Covers TRL SFTTrainer setup, chat-template rendering + assistant-only loss masking, full vs LoRA/QLoRA, multi-GPU via accelerate, and the over-memorization/loss-collapse caveat with learning-rate guidance. Trigger: fine-tune / instruction-tune / distill into a model on labeled text."
metadata:
  version: "0.1.0"
  related_skills: [llm-tuning, tuning-methodology, parameter-efficient-tuning, model-merging, merge-corrected-sft, llm-evaluation]
---

# Supervised fine-tuning (SFT)  [validated]

## Overview
Train a causal LM to imitate target responses (instruction-tuning, or sequence-level **distillation** on a
teacher's outputs — no teacher logits needed). Use TRL's `SFTTrainer`.

**Core principle:** SFT imitates the *text* of the targets. On narrow/templated data it memorizes fast — measure generalization, don't assume it.

## When to use
- You have `prompt → response` pairs (or chat `messages`), including distilled/teacher-generated data.
- Goal: instruction-following, a response style, or reasoning transferred from a stronger model.

### When NOT to use
- Only raw unlabeled text → `continual-pretraining`. Preference pairs → `preference-optimization`.
- Just combining checkpoints → `model-merging`.

## Setup (TRL)
Template: `scripts/sft_worker.py` (one epoch; launch via `accelerate launch` for multi-GPU). Essentials:
- **Tokenizer / chat template:** render `messages` with `tokenizer.apply_chat_template(..., add_generation_prompt=False)`. If the base has no chat template, use the instruct-model tokenizer (same family) and save it alongside the checkpoint.
- **Masking:** full-sequence loss is simplest and works (the long assistant turn dominates). Assistant-only masking (`assistant_only_loss` / a completion-only collator) is better if the template supports it.
- **SFTConfig knobs:** `max_length`, `packing`, `per_device_train_batch_size` × `gradient_accumulation_steps` × `num_gpus` = effective batch; `bf16=True`, `gradient_checkpointing=True`, cosine schedule, `warmup_ratio≈0.03`.
- **Multi-GPU:** plain `accelerate launch --num_processes N` with a DDP config; for big full-FT use FSDP.

## The over-memorization caveat  [validated]
On heavily-templated data, train loss can collapse to ~0.02 with ~99% token accuracy within tens of steps —
the model memorizes the *format*, not necessarily the reasoning. Lowering lr (e.g. 1e-5 → 5e-6) slows but
may not prevent it. **Mitigations:** lower lr, fewer epochs, assistant-only loss, more diverse data, and —
the validated one — pair SFT with a merge correction (`merge-corrected-sft`). Always confirm with a full
benchmark eval vs the original-model control; don't trust low train loss as "it learned".

## Decisions
- **Full vs LoRA/QLoRA:** full FT gives a clean delta for merging but costs memory; LoRA/QLoRA enables many
  cheap runs (and must be materialized to full weights before merging). See `parameter-efficient-tuning`.
- **lr:** start 1e-5 (full) / 1e-4–2e-4 (LoRA); use `hyperparameter-sweep` to choose, but note small-budget
  proxies under-train low lr (a real confound).
- **Epochs:** few (1–3). Watch for loss collapse; more epochs ≠ better generalization.

## Common mistakes
- Treating low train loss as success (it's often memorization). Measure on held-out benchmarks.
- Right-padding for eval generation (use left padding) — but that's an eval concern (`llm-evaluation`).
- Merging a LoRA adapter directly without materializing it to full weights first.

## Integration
Feeds checkpoints to `model-merging` / `merge-corrected-sft`; measured by `llm-evaluation`; tuned by
`hyperparameter-sweep`; all claims go through `tuning-methodology`.
