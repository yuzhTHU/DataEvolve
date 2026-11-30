# DataEvolve

[简体中文](README.zh.md)

DataEvolve searches for representations of neural activity whose current state predicts its next-frame increment. The default search ranks candidates by prediction R² on separate training blocks and estimates a revisit-based R² ceiling for each. PySR evaluates the winner on a reserved test segment.

The search loads a `BrainNeuronData` recording from `data/processed`. Each step returns the transformed activity with aligned frame and node annotations. See the [data loading example](data/README.md).

## Run a search

Set `INTERN_API_KEY` in the environment or in the project's `.env` file, then run the following command from the repository root.

```bash
scripts/261128搜索.sh
```

The default search uses every frame. If the recording has more than 512 nodes, the search samples 512 with seed 0. Use `--nodes all` to include every node. The first 75% of frames form the training segment, followed by a 256-frame gap and a held-out test segment. Round zero compares the identity, one node, the node mean and a fixed causal narrowband filter applied to that mean. Intern-S2 then proposes three candidates per round for 50 rounds. The default operations can be replayed causally in the same coordinates on a new segment.

For a small local comparison of the starting pipelines, run the following command. Omit `--no-pysr` to validate the winner with PySR as well. With `--rounds 0`, only the explicit choice of `LLMEvaluator` calls a language model.

```bash
scripts/261128搜索.sh --frames 16384 --nodes 4 --rounds 0 --no-pysr
```

The terminal prints one progress line per round and marks each new leader. The default evaluator ranks candidates by **prediction R² across training blocks**. The final **PySR test R²** measures how the frozen formulas perform on the reserved segment. For other objectives, use `--evaluator`. `KaplanGlassEvaluator` scores direction consistency when a trajectory revisits a region. `WeightedEvaluator` combines numerical scores according to `--weights`. `LLMEvaluator` adds a model review to Kaplan–Glass scoring, with zero review weight by default.

Read `summary.txt` in the run directory for the full revisit search results. It compares PySR's held-out squared error with always guessing the training mean increment, shows how much the best tested low-degree polynomial gained or lost against the affine fit, and identifies candidates with informative conditional ceilings. When the winner uses a narrowband filter, the frozen PySR formula is also scored on eight synchronized shuffles of the raw test frames, replaying the same filter. Shuffles stay within continuous runs and annotated states.

Each run creates a directory under `results/scripts/261128搜索/`. Operation details and diagnostic messages go to `run.log` by default. Use `--log-level DEBUG` to see them in the terminal. `result.json` contains candidate scores and reasons for failures. `best.json` contains the winner's steps. The revisit search freezes its training audit in `best_metrics.json` before recording the formulas, held-out scores, baselines and controls.

Ctrl+C exits with code 130. The run keeps evaluated candidates and failure reasons in `result.json` and writes `best.json` when a candidate has a valid score. If interrupted during PySR validation, the training report remains in `best_metrics.json`. A search or validation failure exits with code 1. See `run.log` for the cause.

To see what an explicit formula can already achieve, inspect `pysr.formula_floor` in `best_metrics.json`. By default the search scores the training mean, an affine fit, quadratic and cubic polynomials including interactions, and PySR on the same held-out rows. The highest measured R² lower-bounds the best formula on those rows for any class containing the winning formula. Set `--formula-degree 1` to keep only the mean and affine fit alongside PySR, or `2` to add the quadratic. These fits also supply a training-only diagnostic. The approximate one-sided 95% population lower limit uses spaced time blocks and adjusts for every predeclared formula, including unavailable degrees. It assumes representative, weakly dependent blocks. For the score achieved by this specific PySR run, see `witnesses.pysr`. [Mathematical note](notes/261130显式公式能达到的R2下界.md)

PySR gets 30 search seconds per output, plus Julia startup and compilation. Use `--pysr-seconds` to change the budget, `--pysr-options '{"maxsize":40,"niterations":200}'` to change the search configuration, and `--pysr-python` to select a Python environment with PySR and Julia.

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
