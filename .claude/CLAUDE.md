# llm-tuning-lab - maintainer guide

This plugin is a **suite of instructional skills** for LLM tuning / post-training. Skills are guidance
(`SKILL.md` + copy-paste templates in each skill's `scripts/`), **not** an installed Python package.

## Skill index
- **Backbone:** `llm-tuning` (umbrella + decision tree), `tuning-methodology` (rigor + experiment design).
- **Techniques:** `supervised-finetuning`, `parameter-efficient-tuning`, `continual-pretraining`,
  `preference-optimization`, `model-merging`, `merge-corrected-sft`.
- **Eval + ops:** `llm-evaluation`, `hyperparameter-sweep`, `experiment-ops`.

## Conventions (keep consistent when editing)
- Each skill: `skills/<name>/SKILL.md` with frontmatter `name` (lowercase-hyphen), `description`
  (third-person, trigger/symptom-led, ≤1024 chars), `metadata.version`, `metadata.related_skills`.
- Body shape: Overview → When to use / When NOT → decision flow → method + inline code → rigor checklist /
  common mistakes → Integration with other skills. Heavy detail → `references/`; runnable templates →
  `scripts/`.
- **Every skill links back to `tuning-methodology`** - the rigor backbone is non-negotiable.
- Mark guidance as **[validated]** (empirically backed by the worked example) vs **[method-derived]**
  (from established practice) so users know the evidence level. The merge-corrected SFT path is the
  validated flagship; CPT / DPO / QLoRA skills are method-derived.

## Provenance
Distilled from the `distributed_training` study (merge-corrected SFT distillation into Qwen3.5-0.8B) and
generalized. See `shared/worked-example.md`. Code templates were lifted from that repo's `distill/`
package and unit-tested there (`tests/test_*.py` are the oracle for the merge math, decision policy, and
metric aggregation).

## Verify after edits
- `python scripts/validate.py` (frontmatter YAML parses, `name` lowercase-hyphen, `description` ≤1024,
  `plugin.json` valid JSON, every `related_skills` resolves to an existing skill).
