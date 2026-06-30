---
name: preference-optimization
description: "Use to align a model to preferences/feedback (post-SFT) from chosen/rejected pairs, without a separate reward model: DPO, ORPO, KTO via TRL. Covers data format, the reference model, the beta knob, ORPO (SFT+preference in one), KTO (binary good/bad signals), and when preference optimization beats more SFT. Trigger: align / RLHF-lite / DPO / ORPO / KTO / preference pairs / make the model prefer X over Y."
metadata:
  version: "0.1.0"
  related_skills: [llm-tuning, tuning-methodology, supervised-finetuning, parameter-efficient-tuning, llm-evaluation]
---

# Preference optimization (DPO / ORPO / KTO)  [method-derived]

## Overview
Shift a model toward *preferred* behavior using preference data, skipping a separate reward model. Usually
applied **after SFT** (the model must already be reasonably on-distribution).

**Core principle:** optimize the relative likelihood of chosen vs rejected responses; it changes preferences/style, not raw knowledge.

## When to use
- You have feedback as **chosen/rejected pairs** for the same prompt (or binary good/bad labels for KTO).
- Goal: tone, helpfulness, format adherence, safety, or reducing a bad behavior — alignment, not new facts.

### When NOT to use
- You want new capability/knowledge → `supervised-finetuning` / `continual-pretraining`.
- You have no preference signal, only gold responses → SFT.

## Methods (TRL trainers)
- **DPO:** `DPOTrainer` on `{prompt, chosen, rejected}`. Needs a frozen **reference model** (usually the
  SFT checkpoint). Knob **`beta`** (~0.1) controls how far from the reference you move (higher = stay close).
- **ORPO:** `ORPOTrainer` — combines SFT + preference in *one* stage (no separate reference model); good
  when you'd otherwise do SFT-then-DPO and want it simpler/cheaper.
- **KTO:** `KTOTrainer` — uses **binary** desirable/undesirable labels (no pairs needed); use when you only
  have thumbs-up/down style signal.

## Practical notes
- **Data format:** chat `{prompt, chosen, rejected}` (DPO/ORPO) or `{prompt, completion, label}` (KTO);
  render with the chat template.
- **Start from the SFT model**; keep `beta` modest to avoid reward-hacking/degeneration.
- **lr** lower than SFT (~5e-7–5e-6 for DPO). Works with LoRA/QLoRA (`parameter-efficient-tuning`).
- **Watch for** over-optimization: outputs get terse/evasive or repetitive. Eval on capability *and* the
  target behavior, vs the pre-alignment control.

## Common mistakes
- DPO on a base model that never had SFT (off-distribution → unstable).
- Forgetting the reference model (DPO) or letting `beta` too low (drifts far, degenerates).
- Only measuring the target behavior, not the general-capability retention (regression check).

## Integration
Follows `supervised-finetuning`; can be PEFT-ified (`parameter-efficient-tuning`); measured by
`llm-evaluation` (+ a behavior-specific eval); claims via `tuning-methodology`. [method-derived — not run in
the worked example; follows established TRL practice.]
