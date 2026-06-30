---
name: llm-evaluation
description: "Use to benchmark LLM checkpoints with EleutherAI lm-evaluation-harness: choosing tasks (GSM8K/MMLU/ARC/etc.), completion vs chat-template mode, extracting the right primary metric, aggregating, capturing per-task standard errors for error bars, in-loop limited vs final full eval, offline dataset caching (HF_HUB_OFFLINE) and retry-on-5xx. Trigger: evaluate / benchmark a model, compare checkpoints, get accuracy + error bars on GSM8K/MMLU/ARC."
metadata:
  version: "0.1.0"
  related_skills: [llm-tuning, tuning-methodology, merge-corrected-sft, hyperparameter-sweep, experiment-ops]
---

# LLM evaluation (lm-evaluation-harness)  [validated]

## Overview
Measure checkpoints reproducibly with `lm-eval`. The eval is where claims live or die — so capture
**error bars** and compare **apples-to-apples**.

**Core principle:** same tasks, same mode, same n across all checkpoints (incl. the original-model control); report metric ± stderr.

## When to use
- Comparing tuned/merged checkpoints, or any model vs the original control.
- In-loop selection inside a recipe/sweep (cheap), and final reporting (full).

## Tasks & metrics
- Pick a *few* with the right shape: **GSM8K** (math reasoning, `exact_match`, generative), **MMLU**
  (knowledge, `acc`, 57 subtasks — slow), **ARC-Challenge** (`acc_norm`). Add coding (HumanEval/MBPP),
  IFEval, TruthfulQA as the objective demands.
- **Primary metric extraction:** prefer `exact_match` > `acc_norm` > `acc`; strip the `,filter` suffix.
  Template: `scripts/eval_bench.py` (`primary_metric` / `aggregate` / `primary_stderr`).

## Modes — pick ONE and keep it fixed
- **Completion mode (no chat template):** comparable across base/instruct/SFT/merged — the default for
  apples-to-apples merge/SFT studies.
- **Chat-template mode:** better reflects deployed instruct behavior, but absolute numbers differ — don't
  mix modes within a comparison. (Qwen3-style "thinking" can pollute short-answer tasks; disable it.)

## Two tiers (don't conflate)
- **In-loop / proxy:** `--limit N` (e.g. 32–200) for fast per-epoch/per-trial decisions. High variance.
- **Final:** **no limit** (full set) for any reported number; also evaluate the **original control**.

## Error bars & significance
Return per-task **stderr** (lm-eval emits `<metric>_stderr`). Aggregate SE ≈ `sqrt(Σ SEᵢ²)/K`. A
difference is meaningful only if `Δ ≳ 2·SE_diff`. Hand off significance reasoning to `tuning-methodology`.

## Robustness / speed
- **Offline cache:** once datasets are downloaded, run with `HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1` so
  lm-eval doesn't make per-load HF metadata calls (the source of transient 504s). Data is read from cache.
- **Retry** the eval call on transient HF 5xx (template wraps `simple_evaluate` with backoff) so a network
  blip can't kill a multi-hour run.
- MMLU expands to 57 subtasks → with `limit=N` that's 57·N docs; budget accordingly.

## CLI / usage
`python scripts/eval_bench.py --models <m1> <m2> ... --tasks gsm8k,mmlu,arc_challenge --limit 0 --device cuda:0`
(`--limit 0` = full). Programmatic: `run_benchmarks(path, tasks, limit, with_stderr=True)`.

## Common mistakes
- Reporting `limit`ed numbers as results. Mixing completion vs chat mode. Omitting the control.
- Quoting a metric without its stderr; claiming sub-2σ differences.

## Integration
Scores `model-merging` / `supervised-finetuning` / `merge-corrected-sft`; drives `hyperparameter-sweep`
decisions; results flow to `experiment-ops`; significance via `tuning-methodology`.
