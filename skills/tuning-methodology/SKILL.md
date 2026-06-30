---
name: tuning-methodology
description: "Use whenever tuning, fine-tuning, post-training, or merging an LLM and you need to claim it improved something. The rigor backbone: state a hypothesis, change one variable, keep the original-model control, use a cheap proxy then a full eval with error bars and significance, report threats-to-validity, and make it reproducible. Invoke before claiming any result, comparing checkpoints, or writing up a tuning experiment."
metadata:
  version: "0.1.0"
  related_skills: [llm-tuning, llm-evaluation, hyperparameter-sweep, experiment-ops, merge-corrected-sft]
---

# Tuning methodology (the rigor backbone)

## Overview
Tuning an LLM is an **experiment**, not a vibe. Most "my fine-tune is better" claims are noise. This skill
makes claims defensible: control + one variable + full eval + error bars + significance + honest write-up.

**Core principle:** a difference is real only if it exceeds the evaluation noise. Report what's within noise as within noise.

## When to use
- Before claiming a tune/merge "improved" anything.
- When comparing two or more checkpoints.
- When designing a tuning run (so you build in the control + tracking from the start).
- When writing a report or model card.

### When NOT to use
- Pure engineering/plumbing changes with no performance claim (just run the unit/smoke checks).

## The experiment loop
```
hypothesis → change ONE variable → train (cheap proxy in-loop) → FULL eval vs the ORIGINAL-model control
→ error bars + significance → threats-to-validity → reproducible write-up
```

## Non-negotiables
1. **Control = the original, untrained model**, evaluated on the *same* suite, *same* mode. Always include it. (See `llm-evaluation`.)
2. **One variable at a time** (lr, OR method, OR α, OR epochs). If you change several, you can't attribute the effect.
3. **Cheap proxy for decisions, full eval for claims.** In-loop evals use `limit=N` to be fast; never report those as results — they're high-variance (see numbers below).
4. **Error bars.** Report each metric ± standard error (lm-eval emits per-task stderr; capture it).
5. **Significance.** Δ vs control is meaningful only if `Δ ≳ 2·SE_diff`, where `SE_diff ≈ sqrt(SE_a² + SE_b²)`. For an aggregate of K benchmarks, `SE_agg ≈ sqrt(Σ SEᵢ²)/K`.
6. **Single-seed ≠ significant.** One run can't establish significance across seeds — say so; run multiple seeds if the claim matters.
7. **Reproducibility.** Record the exact command, **commit hash**, env versions, **seed**, and the full config.

## Reproducible config pattern
Resolve `dataclass defaults → YAML → --set key=value`, then **coerce to the field's annotated type** so
`--set lr=2e-5` reaches the optimizer as a float (PyYAML parses `2e-5` as a *string*). Template:
`scripts/config.py` (`_coerce` + `load_config`). This makes every run a typed, logged, replayable config.

## Significance worked rule (from the worked example)
Full-eval sample sizes → analytic SE: GSM8K n≈1319 → ±0.013; MMLU n≈14042 → ±0.004; ARC-C n≈1172 → ±0.014;
aggregate ≈ ±0.007. So a +0.010 aggregate gain is ≈1.1σ → **not** significant; a +3.7-pt GSM8K gain is ≈2σ
→ marginally significant. At `limit=32`, GSM8K/ARC SE ≈ ±0.06–0.09 (ranking only, never claims).

## Common mistakes
- Reporting in-loop `limit`ed numbers as the result. (They're noisy proxies.)
- No original-model control → "better than what?".
- Changing lr *and* method *and* data, then attributing the win to one.
- Claiming a sub-σ aggregate bump. Quote the SE; if Δ < 2·SE, it's noise.
- Comparing a chat-template eval against a completion-mode eval.

## Full checklist
See `../../shared/rigor-checklist.md` (copy it into your report). Worked example: `../../shared/worked-example.md`.

## Integration with other skills
`llm-tuning` routes here first. `llm-evaluation` provides the error bars; `hyperparameter-sweep` uses the
cheap-proxy idea; `experiment-ops` logs/tracks and writes the threats-to-validity section; every technique
skill (`supervised-finetuning`, `model-merging`, `merge-corrected-sft`, …) defers result-claims to this skill.
