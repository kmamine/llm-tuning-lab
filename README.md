<div align="center">

# 🧪 llm-tuning-lab

### Tune and post-train LLMs the way a careful researcher would.

*A Claude Code plugin: a suite of 11 instructional skills that pick the right method for your goal,
run it as a controlled experiment, measure it with error bars and significance, and publish it reproducibly.*

![Claude Code plugin](https://img.shields.io/badge/Claude_Code-plugin-8A2BE2)
![Skills](https://img.shields.io/badge/skills-11-blue)
![License](https://img.shields.io/badge/license-MIT-green)
![Python](https://img.shields.io/badge/python-3.12%2B-3776AB)
![Stack](https://img.shields.io/badge/TRL%20·%20PEFT%20·%20lm--eval%20·%20MLflow-grey)

</div>

---

## ✨ Why this exists

Most "my fine-tune is better" claims are noise. This plugin encodes a discipline: **method follows
objective**, every result goes through a **rigor backbone** (control + one variable + full eval + error
bars + significance), and the patterns are not hypothetical - they were **distilled from a real study**
([merge-corrected SFT distillation into Qwen3.5-0.8B](shared/worked-example.md)) and generalized to any HF
causal LM and dataset.

> **Guidance, not a library.** Each `SKILL.md` teaches *when* and *how*, with compact code patterns and
> copy-paste templates in `scripts/`. Nothing to `pip install`.

## 🗺️ The suite at a glance

```mermaid
flowchart TB
    subgraph BACKBONE [" 🧭 Backbone "]
        LT["<b>llm-tuning</b><br/>start here · decision tree"]
        TM["<b>tuning-methodology</b><br/>controls · error bars · significance"]
    end
    subgraph TECH [" 🔧 Techniques "]
        SFT["supervised-finetuning"]
        PEFT["parameter-efficient-tuning<br/>LoRA · QLoRA"]
        CPT["continual-pretraining"]
        PO["preference-optimization<br/>DPO · ORPO · KTO"]
        MM["model-merging<br/>TIES · DARE · SLERP · ..."]
        MCS["⭐ merge-corrected-sft"]
    end
    subgraph OPS [" 📊 Eval & Ops "]
        EV["llm-evaluation"]
        HS["hyperparameter-sweep"]
        XOPS["experiment-ops<br/>track · publish · figures"]
    end

    LT --> TECH
    TECH --> EV --> XOPS
    HS -. tunes .-> TECH
    TM -. governs every claim .-> TECH
    TM -.-> EV

    classDef star fill:#fff3c4,stroke:#d4a000,stroke-width:2px;
    class MCS star;
```

## 🧩 Skills

| | Skill | Use it when you need to... |
|---|---|---|
| 🧭 | **llm-tuning** | start here: scope the goal and route to the right method |
| 🧭 | **tuning-methodology** | run any tuning job as a rigorous experiment (controls, error bars, significance, repro) |
| 🔧 | **supervised-finetuning** | SFT on chat/instruction or distillation data (TRL, masking, multi-GPU, full or LoRA) |
| 🔧 | **parameter-efficient-tuning** | LoRA / QLoRA / adapters (rank, target modules, memory math, merge materialization) |
| 🔧 | **continual-pretraining** | domain-adapt on raw text without forgetting (packing, replay) |
| 🔧 | **preference-optimization** | align with DPO / ORPO / KTO on preference pairs |
| 🔧 | **model-merging** | combine checkpoints (linear / TIES / DARE / SLERP / breadcrumbs / DELLA); when each applies |
| ⭐ | **merge-corrected-sft** | the flagship recipe: iterative SFT + per-epoch benchmark-gated merge correction |
| 📊 | **llm-evaluation** | benchmark with lm-evaluation-harness (metrics, ±stderr, completion vs chat, offline) |
| 📊 | **hyperparameter-sweep** | autonomously search hyperparameters with a keep/discard proxy loop |
| 📊 | **experiment-ops** | track (MLflow), publish to the Hub with a rigorous model card, make report figures |

## 🚀 Install

In Claude Code, add this repo as a marketplace and install the plugin:

```text
/plugin marketplace add kmamine/llm-tuning-lab
/plugin install llm-tuning-lab@llm-tuning-lab
```

Or from a local clone:

```text
/plugin marketplace add /path/to/llm-tuning-lab
/plugin install llm-tuning-lab@llm-tuning-lab
```

## 🧑‍💻 Use

```text
1. Just say what you want:
     "fine-tune Llama-3.2-1B on my support transcripts without forgetting"
     "merge these two checkpoints"   ·   "is my tuned model actually better?"
2. Or invoke directly:  /llm-tuning   (routes you to the rest)
```

**Routing cheat-sheet** (the `llm-tuning` decision tree):

```text
only checkpoints, no data        ->  model-merging
raw domain text                  ->  continual-pretraining (+ merge back)
prompt -> response pairs         ->  supervised-finetuning  (full or LoRA/QLoRA)
preference pairs / alignment     ->  preference-optimization
low VRAM / many experiments      ->  parameter-efficient-tuning
SFT but worried about forgetting ->  merge-corrected-sft   ⭐
always, to measure / search / ship -> llm-evaluation · hyperparameter-sweep · experiment-ops
```

## 📈 From the worked example

The flagship recipe, run end-to-end on Qwen3.5-0.8B (full benchmarks, ±1 SE):

| model | GSM8K | MMLU | ARC-C |
|---|---|---|---|
| original (before tuning) | 0.326 ±0.013 | 0.481 ±0.004 | 0.375 ±0.014 |
| **SFT + merge** | **0.363 ±0.013** | 0.481 ±0.004 | 0.370 ±0.014 |

Reasoning up (**GSM8K +3.7 pts, ~2σ**), general knowledge retained, aggregate gains honestly reported as
within noise on a single run. Full write-up + figures: [`shared/worked-example.md`](shared/worked-example.md)
and the published model `Amine-CV/Qwen3.5-0.8B-Mythos-Distill`.

## 🏷️ Evidence tags

Each skill marks its guidance so you know the evidence level:

- **[validated]** - backed by the worked example (SFT, merging, the merge-corrected recipe, evaluation).
- **[method-derived]** - from established practice + this repo's scaffolding (CPT, DPO/ORPO/KTO, QLoRA).

## 📂 Layout

```text
llm-tuning-lab/
├── .claude-plugin/plugin.json   # plugin manifest
├── skills/<name>/
│   ├── SKILL.md                 # when + how (the instruction)
│   └── scripts/                 # copy-paste, unit-tested code templates
├── shared/                      # rigor checklist + worked example
└── scripts/validate.py          # frontmatter / cross-link checker
```

## 📜 License
MIT. The skills reference open tools (Transformers, TRL, PEFT, lm-evaluation-harness, MLflow) and an
Apache-2.0 dataset in the worked example. Respect each model and dataset's own license.
