# DataEvolve

[简体中文](README.zh.md)

DataEvolve searches for representations of neural activity whose current state predicts its next-frame increment. The default search ranks candidates by prediction R² on separate training blocks and estimates a revisit-based R² ceiling for each. PySR evaluates the winner on a reserved test segment.

The search loads a `BrainNeuronData` recording from `data/processed`. Each step returns the transformed activity with aligned frame and node annotations. See the [data loading example](data/README.md).

## Run a search

Set `INTERN_API_KEY` in the environment or in the project's `.env` file, then run the following command from the repository root.

```bash
scripts/261128搜索.sh
```

The defaults use four reproducibly sampled nodes and the first 16,384 frames. The first 75% of frames form the training segment, followed by a 256-frame gap and a held-out test segment. Round zero compares the identity and node mean. Intern-S2 then proposes three candidates per round for 50 rounds. Use `--rounds 3` for a short search or `--rounds 0` for a local baseline comparison including PySR. The default operations can be replayed causally in the same coordinates on a new segment. Narrowband filtering can itself induce predictable oscillations, so the scores describe the processed dynamics.

Each run creates a directory under `results/scripts/261128搜索/`. `result.json` contains the candidates' training scores and ceilings. `best.json` contains the winner's steps. `best_metrics.json` freezes its training audit, then records the formulas, pooled test R² and ceiling minus test R². A positive gap means the discovered formulas scored below the ceiling. The conservative ceiling falls back to 1 unless the audit status is `supported`.

PySR gets 30 search seconds per output, plus Julia startup and compilation. Use `--pysr-seconds` to change the budget, `--pysr-options '{"maxsize":40,"niterations":200}'` to change the search configuration, and `--pysr-python` to select a Python environment with PySR and Julia. Use `--no-pysr` for training-only search. Other evaluators remain available through `--evaluator`.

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
