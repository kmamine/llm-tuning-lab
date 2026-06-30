---
name: llm-tuning
description: "Start here for any LLM tuning, fine-tuning, post-training, domain-adaptation, alignment, distillation, or model-merging task. Scopes the goal (objective x data x compute), routes to the right technique skill via a decision tree, and enforces the rigor backbone. Use when the user says: fine-tune / train / adapt / distill / align / merge / post-train a model, or asks which method to use."
metadata:
  version: "0.1.0"
  related_skills: [tuning-methodology, supervised-finetuning, parameter-efficient-tuning, continual-pretraining, preference-optimization, model-merging, merge-corrected-sft, llm-evaluation, hyperparameter-sweep, experiment-ops]
---

# LLM tuning (start here)

## Overview
The umbrella skill: figure out **what you're actually trying to change** in the model, pick the method
that fits the **data you have** and the **compute you have**, and run it as a controlled experiment.

**Core principle:** method follows objective × data × compute — and every result goes through `tuning-methodology`.

## Step 1 — scope the goal (ask/establish)
- **Objective:** new *knowledge/domain* · *reasoning/skills* · *instruction-following/format* · *style/persona* · *alignment/preferences* · *combine existing models*.
- **Data you have:** raw text (unlabeled) · prompt→response (SFT) · preference pairs (chosen/rejected) · just other checkpoints (no data).
- **Compute/budget:** 1 small GPU · multi-GPU · time cap · must stay cheap (PEFT/QLoRA).
- **Constraint:** must not forget general capability? (almost always yes for small models.)

## Step 2 — route (decision tree)
```
Have only checkpoints, no data?            -> model-merging
Raw domain text, want knowledge?           -> continual-pretraining   (+ merge back to guard forgetting)
Prompt->response pairs (incl. distillation)-> supervised-finetuning   (full or PEFT)
Preference pairs / alignment?              -> preference-optimization (DPO/ORPO/KTO)
Low VRAM / many experiments?               -> parameter-efficient-tuning (LoRA/QLoRA) [applies to SFT/DPO/CPT]
SFT but worried about forgetting?          -> merge-corrected-sft     (the validated flagship recipe)
Always, to measure:                        -> llm-evaluation
To search hyperparameters:                 -> hyperparameter-sweep
To track / publish / report:               -> experiment-ops
```

## Step 3 — run it rigorously
Before training: read `tuning-methodology` and lock in the **original-model control**, a fixed **seed**, a
typed **config**, and **tracking**. Use a **cheap proxy** for in-loop decisions; a **full eval with error
bars** for any claim.

## Method-at-a-glance
| Objective | Method | Skill | Evidence |
|---|---|---|---|
| reasoning/skills from teacher outputs | SFT (seq-level distillation) | `supervised-finetuning` | [validated] |
| domain knowledge from raw text | continual pretraining | `continual-pretraining` | [method-derived] |
| alignment from preferences | DPO/ORPO/KTO | `preference-optimization` | [method-derived] |
| cheap/efficient any of the above | LoRA/QLoRA | `parameter-efficient-tuning` | [method-derived] |
| combine checkpoints | merging | `model-merging` | [validated] |
| SFT + anti-forgetting | iterative SFT+merge | `merge-corrected-sft` | [validated] |

## Common mistakes
- Jumping to a method before naming the objective and checking the data type.
- Using full fine-tuning when LoRA/QLoRA would let you run 10× more experiments.
- Skipping the original-model control, so "better" is unanchored.

## Integration
Routes to every other skill; defers all result-claims to `tuning-methodology`. Worked example + evidence
levels: `../../shared/worked-example.md`.
