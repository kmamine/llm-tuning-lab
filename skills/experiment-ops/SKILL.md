---
name: experiment-ops
description: "Use to make a tuning run traceable, publishable, and presentable: best-effort MLflow tracking (library or REST), publishing a checkpoint to the Hugging Face Hub with a rigorous model card (benchmarks +/-stderr, training trajectory, losses, threats-to-validity, CITATION), and generating report figures (benchmark bars with error bars, per-epoch method comparison, loss curves) plus rendering a Mermaid algorithm diagram to PNG for renderers that don't draw Mermaid. Trigger: track experiments, log to MLflow, publish model + model card to HF, make result figures / a report."
metadata:
  version: "0.1.0"
  related_skills: [llm-tuning, tuning-methodology, llm-evaluation, hyperparameter-sweep, merge-corrected-sft]
---

# Experiment ops (track · publish · report)  [validated]

## Overview
The "make it real and shareable" stage: log everything, publish the chosen checkpoint with an honest model
card, and produce figures + a report.

**Core principle:** tracking and publishing are best-effort and must never lose or block a run; the model card states results with error bars and threats-to-validity, not hype.

## Tracking (MLflow) - template `scripts/tracking.py`
- Log **params + per-metric values** for every candidate/trial (tag with epoch/candidate/winner so the
  trajectory is reconstructable). Resolve URI: explicit > `$MLFLOW_TRACKING_URI` > default localhost:5000.
- **Best-effort:** wrap in try/except; a tracking hiccup prints a warning and no-ops - it never aborts
  training. Sanitize metrics (drop NaN/inf).
- Client vs server: log via the `mlflow` **library** if installed; if you can't install it, log via the
  **REST API** (`/api/2.0/mlflow/...`) with `requests` - same effect, no dependency.

## Publish to the Hub - template `scripts/publish_hub.py`
- `create_repo(exist_ok=True)` + `upload_folder` (large weights dedupe on re-upload).
- **Model card** (README.md) carries: frontmatter (license, `base_model`, `datasets`, tags) → method
  summary → usage snippet → **benchmark table with ±stderr** → per-epoch comparison + **training
  trajectory** (the "road taken") → training **losses** → intended-use/limitations → **threats-to-validity**
  → license. Pull the full metric dump from MLflow; parse losses from the run log.
- Keep the card **honest**: distinguish "nominally best" from "significantly better" (see `tuning-methodology`).

## Report figures - template `scripts/make_figures.py`
- Final benchmarks as grouped bars **with ±1 SE error bars**; per-epoch method comparison (lines, winner
  marked); training-loss curve (shows over-memorization). Read from committed artifacts (results JSON/MD).
- **Diagrams:** keep a live Mermaid flowchart in GitHub READMEs (renders natively). For the **HF card** (and
  other non-Mermaid renderers) render the same Mermaid to a **PNG** (e.g. via the `mermaid.ink` service) and
  embed the image instead - README stays the single source of the diagram.

## Reproducibility to record
Exact command, **commit hash**, env versions, **seed**, full config, and a `CITATION.cff`. (This is the
publish-side half of the `tuning-methodology` reproducibility requirement.)

## Common mistakes
- Letting a tracking/upload error kill or stall the training loop (make it best-effort + backgrounded).
- A model card that quotes metrics without stderr or omits limitations/threats-to-validity.
- Embedding a raw ```mermaid block in a renderer that shows it as code (use the PNG there).

## Integration
Consumes `llm-evaluation` results + `hyperparameter-sweep`/`merge-corrected-sft` trajectories; the model
card and report enforce `tuning-methodology`'s honesty + reproducibility requirements.
