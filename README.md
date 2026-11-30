# DataEvolve

[简体中文](README.zh.md)

DataEvolve searches for preprocessing steps that make neural activity more predictable for downstream symbolic regression. It first scores the unmodified data. Intern-S2 then proposes combinations of operations such as smoothing and PCA, using Kaplan–Glass scores from earlier rounds to guide the search.

The search loads a `BrainNeuronData` recording from `data/processed`. Each step returns the transformed activity with aligned frame and node annotations. See the [data loading example](data/README.md).

## Run a search

Set `INTERN_API_KEY` in the environment or in the project's `.env` file, then run the following command from the repository root.

```bash
venv/bin/python scripts/261128搜索.py
```

Each preprocessing step and each metric has an independent 60-second timeout by default. For example, `--operation-timeout 60 --metric-timeout 10` allows 60 seconds per step and 10 per metric per continuous segment. If a step times out, the search records its name and continues with the next candidate.

Each run creates a directory under `results/scripts/261128搜索/`. `best.json` contains the steps of the highest-scoring pipeline, and `result.json` lists the candidates and their scores.

## Code structure

See the [metrics guide](src/metrics/README.md) for the search scores. To assess predictable R² from training states and increments, import `assess_revisit_ceiling` from `src.metrics`. [Training revisit estimator](src/metrics/predictability/)

The [experiment archive](playground/legacy/README.md) contains the earlier shell extrapolations, narrowband PySR studies, and native benchmark kernels. The [Lean proofs](notes/261130复访可预测性指标的Lean证明/) live alongside the research notes.

```mermaid
flowchart TD
    A["scripts/*.sh<br/>(launch scripts)"] --> B["scripts/*.py<br/>(experiment scripts)"]
    B --> C["src/search/evolve.py<br/>(search loop)"]
    C --> D["src/api/<br/>(LLM API)"]
    C --> E["src/operations/<br/>(preprocessing primitives)"]
    C --> F["src/evaluator/<br/>(evaluators)"]
    F --> G["src/metrics/<br/>(metrics)"]
```
