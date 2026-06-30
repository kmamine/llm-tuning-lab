---
name: parameter-efficient-tuning
description: "Use to fine-tune on a tight VRAM/compute budget or to run many cheap experiments: LoRA, QLoRA (4-bit), and adapters. Covers when PEFT beats full fine-tuning, choosing rank and target modules, the memory math, QLoRA quantization, and materializing an adapter to full weights before merging or publishing. Applies on top of SFT/DPO/CPT. Trigger: LoRA / QLoRA / adapters / low-VRAM / 'fine-tune cheaply'."
metadata:
  version: "0.1.0"
  related_skills: [llm-tuning, tuning-methodology, supervised-finetuning, model-merging, preference-optimization]
---

# Parameter-efficient tuning (LoRA / QLoRA)  [method-derived]

## Overview
Train small low-rank adapters instead of all weights - drastically less memory and far more experiments
per GPU-hour. PEFT is a *modifier* you apply to SFT, DPO, or CPT, not a separate objective.

**Core principle:** freeze the base, learn a low-rank delta; for merging/publishing, materialize the adapter back into full weights.

## When to use
- VRAM-limited (consumer GPU), or you want to sweep many configs cheaply.
- The change is "behavioral/stylistic" rather than large new knowledge (full FT or CPT can capture more).

### When NOT to use
- You need the cleanest possible task-vector for merging studies (full FT gives that), and you have the VRAM.

## Choices
- **LoRA:** `r` (rank) 8-64 (higher = more capacity); `lora_alpha` ≈ `2·r`; `dropout` ~0.05;
  `target_modules` = `all-linear` (simple) or the attention+MLP projections
  (`q_proj,k_proj,v_proj,o_proj,gate_proj,up_proj,down_proj`).
- **QLoRA:** load the base in 4-bit (NF4, double-quant, bf16 compute) + LoRA on top. Same knobs; ~4× less
  base memory at a small speed cost. Use when even LoRA won't fit.
- **Scheduler/lr:** LoRA tolerates higher lr (1e-4-2e-4) than full FT (~1e-5).

## Memory math (rule of thumb)
Full FT ≈ params×(2 bytes weights + 2 grads + 8 optimizer states) ≈ ~12-16 B/param. LoRA trains only the
adapter (tiny) so optimizer/grad memory is negligible; the base is the floor (2 B/param bf16, ~0.5 B/param
4-bit QLoRA). Add activations (cut with `gradient_checkpointing`).

## Materialize before merging/publishing
A LoRA adapter is **not** a full model. Before `model-merging` or publishing, fold it in:
`PeftModel.from_pretrained(base, adapter).merge_and_unload()` then save full weights (see the
`materialise_full` helper in the merging template). Merge studies need full weights to form `δ`.

## Common mistakes
- Trying to merge an adapter directory directly (materialize first).
- Rank too low for a knowledge-heavy task (under-fits); too high wastes the savings.
- Forgetting QLoRA's base stays quantized at inference unless you merge+save in bf16.

## Integration
Layers under `supervised-finetuning` / `preference-optimization` / `continual-pretraining`; feeds
materialized weights to `model-merging`; budget-swept by `hyperparameter-sweep`; claims via `tuning-methodology`.
