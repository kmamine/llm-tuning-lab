# Worked example — the study these skills are distilled from

Every skill in this suite was generalized from one real, end-to-end study, so the patterns are battle-
tested rather than hypothetical.

**Study:** *Merge-corrected iterative SFT distillation into Qwen3.5-0.8B.* Distil Claude-"Mythos"
reasoning data (`WithinUsAI/claude_mythos_distilled_25k`) into `Qwen/Qwen3.5-0.8B`, using model merging
as a per-epoch correction against catastrophic forgetting, with a 7-way merge-method comparison.

**Headline result (full eval, ±1 SE):** the merge checkpoint reached **GSM8K +3.7 pts (≈2σ)** over the
untrained instruct model while **MMLU was retained**; aggregate gains were within noise on a single run —
reported honestly with error bars + threats-to-validity rather than overclaimed.

**Key empirical lessons baked into the skills:**
- SFT on heavily-templated data **over-memorizes fast** (train loss → ~0.02, ~99% token accuracy); lower
  lr slows but doesn't prevent it. → `supervised-finetuning`, `tuning-methodology`.
- **Merging helps most right after the instruct→SFT jump** (epoch 1); once stabilized, plain SFT wins.
  *When* you merge matters more than *which* method. → `merge-corrected-sft`, `model-merging`.
- **Trim-based merges (TIES/DARE-TIES) led** when merging mattered; SLERP was weakest. → `model-merging`.
- Cheap in-loop proxies (`limit=32`) are **too noisy** to draw conclusions — only the full eval with
  stderr supports claims; single-seed runs can't assert significance. → `tuning-methodology`,
  `llm-evaluation`, `hyperparameter-sweep`.

**Artifacts:**
- Code (reference implementation): the `distributed_training` repo (`distill/` package + entrypoints).
- Published model + rigorous model card: `Amine-CV/Qwen3.5-0.8B-Mythos-Distill` on the Hugging Face Hub.
- The lifted code templates in each skill's `scripts/` come straight from that repo and are unit-tested
  there (`tests/test_*.py`).

Where a skill's guidance is backed by this study it is marked **[validated]**; guidance drawn from
established practice (e.g. continual pretraining, DPO, QLoRA) is marked **[method-derived]**.
