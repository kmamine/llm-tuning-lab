# llm-tuning-lab

A Claude Code **plugin** — a suite of **instructional skills** for tuning and post-training large
language models *the way a careful researcher would*: pick the right method for the goal, run it as a
controlled experiment, measure with error bars and significance, and publish reproducibly.

The skills are **guidance, not a library**: each `SKILL.md` teaches *when* and *how*, with compact code
patterns and copy-paste templates (`scripts/`). They were distilled from a real study — a
**merge-corrected iterative SFT distillation into Qwen3.5-0.8B** ([worked example](shared/worked-example.md)) —
and generalized to any HF causal LM + dataset.

## Skills

| Skill | Use it when you need to… |
|---|---|
| **llm-tuning** | start here — scope the goal and route to the right method (decision tree) |
| **tuning-methodology** | run any tuning job as a rigorous experiment (controls, error bars, significance, repro) |
| **supervised-finetuning** | SFT a model on chat/instruction data (TRL, masking, multi-GPU, full or LoRA) |
| **parameter-efficient-tuning** | use LoRA / QLoRA / adapters (rank, targets, memory, merge materialization) |
| **continual-pretraining** | domain-adapt on raw text without forgetting (packing, replay) |
| **preference-optimization** | align with DPO / ORPO / KTO on preference pairs |
| **model-merging** | combine checkpoints (linear/TIES/DARE/SLERP/breadcrumbs/DELLA); when each applies |
| **merge-corrected-sft** | the flagship recipe: iterative SFT + per-epoch benchmark-gated merge correction |
| **llm-evaluation** | benchmark with lm-evaluation-harness (metrics, ±stderr, completion vs chat, offline) |
| **hyperparameter-sweep** | autonomously search hyperparameters with a keep/discard proxy loop |
| **experiment-ops** | track (MLflow), publish to the Hub with a rigorous model card, and make report figures |

## Install

This is a standard plugin layout (`.claude-plugin/plugin.json` + `skills/<name>/SKILL.md`). Add it as a
marketplace / install it in Claude Code, then invoke a skill by name (e.g. `/llm-tuning`,
`/merge-corrected-sft`). Start with **`llm-tuning`**, which routes you to the rest.

## License
MIT. The skills reference open tools (Transformers, TRL, PEFT, lm-evaluation-harness, MLflow) and an
Apache-2.0 dataset in the worked example; respect each model/dataset's own license.
