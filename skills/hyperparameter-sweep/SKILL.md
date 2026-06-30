---
name: hyperparameter-sweep
description: "Use to search hyperparameters (learning rate, merge alpha/density, epochs, LoRA rank, ...) autonomously with a keep/discard proxy loop instead of a hand-run grid: cheap proxy trials (subset + limited eval), keep the best by aggregate, log each to tracking, surface the winner. Covers proxy-fidelity confounds and budget scaling. Trigger: tune/sweep/search hyperparameters, find the best lr, autoresearch-style overnight experiment loop."
metadata:
  version: "0.1.0"
  related_skills: [llm-tuning, tuning-methodology, llm-evaluation, supervised-finetuning, model-merging, experiment-ops]
---

# Hyperparameter sweep (autonomous keep/discard loop)  [validated]

## Overview
Search hyperparameters with a "propose → run cheap → score → keep-or-discard → repeat" loop (the
autoresearch philosophy) over *your own* training recipe - no external framework.

**Core principle:** iterate cheaply (small proxy), keep the best, then confirm the winner with a full run/eval. Proxies rank; full eval decides.

## When to use
- Choosing lr / merge α / density / epochs / LoRA rank when you can't afford a full grid.
- Any knob where a fast directional signal is enough to rank candidates.

## The loop
```
best = None
for trial in candidates:                 # coordinate search beats full grid for a few knobs
    score = run_proxy(trial)             # 1 epoch, data subset, eval --limit small, no final eval
    keep = best is None or score > best  # keep/discard
    if keep: best = trial
    log(trial, score)                    # to tracking (experiment-ops)
report(best)                             # then do ONE full run at `best`
```
Template: `scripts/tune_loop.py` (shells out to the training recipe with `--set` overrides per trial,
parses the in-loop aggregate, logs to a tracking experiment, prints the leaderboard + winner). Make it
**resilient** - one failed trial records NaN and continues, never aborts the sweep.

## Proxy-fidelity confound (read this)  [validated lesson]
A cheap proxy (e.g. 1 epoch on a subset) **under-trains low learning rates**, so it can rank a low lr worse
than it would be on the full run. The proxy is for *ranking*, not absolute truth. In the worked example the
proxy picked lr=5e-6, which did **not** beat the full lr=1e-5 run on full benchmarks. Mitigations: keep the
proxy as close to the real regime as the budget allows; confirm the top 1-2 candidates with a full run;
log a secondary signal (e.g. final train loss / token-accuracy) to catch under/over-fitting.

## Budget scaling
Scale trial count/depth to budget. Cheap proxy ≈ 15-25 min each; a 4-point lr sweep ≈ ~1.5 h, then ~3-4 h
for the winning full run. Cap concurrency to the GPUs you have.

## Common mistakes
- Treating the proxy aggregate as the final result (it's a noisy ranker - see `llm-evaluation`).
- `check=True` on the trial subprocess so one crash kills the whole sweep (catch + continue).
- Sweeping many knobs at once (coordinate-search one at a time; attribute effects - `tuning-methodology`).

## Integration
Drives `supervised-finetuning` / `model-merging` / `merge-corrected-sft` knobs; scores via
`llm-evaluation`; logs via `experiment-ops`; the winner is confirmed under `tuning-methodology`.
