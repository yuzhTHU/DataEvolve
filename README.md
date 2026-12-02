# DataEvolve

[简体中文](README.zh.md)

DataEvolve searches for preprocessing pipelines that transform raw data into a representation whose current state predicts the change from one frame to the next.

## Run a search

Set `INTERN_API_KEY` in your environment or in a `.env` file at the repository root. Then run the search from the repository root.

```bash
scripts/261128搜索.sh
```

Each run creates a directory under `results/scripts/261128搜索/`. By default, `run.log` records operation details and diagnostic messages. `result.json` lists candidate scores and reasons for failures. `best.json` records the steps in the best pipeline.

Press Ctrl+C to stop the search early. The search saves results for candidates evaluated so far, including reasons for failures, in `result.json`. It also saves `best.json` if a candidate has a valid score.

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
