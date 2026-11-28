# DataEvolve

[简体中文](README.zh.md)

DataEvolve searches for preprocessing steps that make neural activity more predictable for downstream symbolic regression. It first scores the unmodified data. Intern-S2 then proposes combinations of operations such as smoothing and PCA, using Kaplan–Glass scores from earlier rounds to guide the search.

The search loads a `BrainNeuronData` recording from `data/processed`. Each step returns the transformed activity with aligned frame and node annotations. See the [data loading example](data/README.md).

## Run a search

Set `INTERN_API_KEY` in the environment or in the project's `.env` file, then run the following command from the repository root.

```bash
venv/bin/python scripts/261128搜索.py
```

Search scoring and the winner report allow 60 seconds per metric by default. Add `--metric-timeout 10` for a 10-second limit. The run records which metrics timed out.

Each run creates a directory under `results/scripts/261128搜索/`. `best.json` contains the steps of the highest-scoring pipeline, and `result.json` lists the candidates and their scores.

## Code structure

```mermaid
flowchart TD
    A["scripts/*.sh<br/>(launch scripts)"] --> B["scripts/*.py<br/>(experiment scripts)"]
    B --> C["src/search/evolve.py<br/>(search loop)"]
    C --> D["src/api/<br/>(LLM API)"]
    C --> E["src/operations/<br/>(preprocessing primitives)"]
    C --> F["src/evaluator/<br/>(evaluators)"]
    F --> G["src/metrics/<br/>(metrics)"]
```
