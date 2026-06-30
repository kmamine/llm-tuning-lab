# Scientific-rigor checklist for LLM tuning experiments

Use this before claiming a tuning change "worked". (Owned by the `tuning-methodology` skill; referenced
by all others.)

## Before you train
- [ ] **Hypothesis** stated in one sentence ("merging back toward instruct preserves MMLU while SFT adds GSM8K").
- [ ] **One variable** changed vs the comparison (lr, method, α, epochs) - not several at once.
- [ ] **Control defined**: the *original, untrained* model is evaluated on the same suite. Always.
- [ ] **Seed fixed** and recorded; **config fully captured** (typed, reproducible - see config-override pattern).

## While you run
- [ ] **Cheap proxy** for in-loop decisions (subset, `limit=N`) - but never report proxy numbers as results.
- [ ] **Track** params + metrics (MLflow/file), best-effort so a tracking hiccup never loses the run.
- [ ] **Cap artifacts** (checkpoints) so disk doesn't blow up; never delete the live/best checkpoint.

## Before you claim a result
- [ ] **Full eval** (no `limit`) for the headline numbers.
- [ ] **Error bars**: report each metric ± its standard error (lm-eval gives per-task stderr).
- [ ] **Significance**: a difference Δ is meaningful only if Δ ≳ 2·SE_diff (SE_diff ≈ √(SE₁²+SE₂²)).
      Aggregate of K benchmarks: SE_agg ≈ √(Σ SEᵢ²)/K.
- [ ] **Single-seed caveat**: one run ≠ significance across seeds. Say so; multi-seed if it matters.
- [ ] **Apples-to-apples**: same eval mode (completion vs chat template) across all checkpoints.

## When you write it up
- [ ] **Threats to validity**: noise, single seed, narrow benchmark suite, over-memorization, eval-mode choice.
- [ ] **Reproducibility**: exact command, commit hash, env versions, seed, configs.
- [ ] **Don't overclaim**: distinguish "nominally best" from "significantly better". Report what's within noise.

## Rules of thumb (from the worked example)
- GSM8K full n≈1319 → SE≈±0.013; MMLU n≈14k → SE≈±0.004; ARC-C n≈1172 → SE≈±0.014.
- At `limit=32`, GSM8K/ARC SE balloons to ≈±0.06-0.09 - fine for ranking, useless for claims.
