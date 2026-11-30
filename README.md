# DataEvolve

[简体中文](README.zh.md)

DataEvolve searches for representations of neural activity whose current state predicts its next-frame increment. The default search ranks candidates by prediction R² on separate training blocks and estimates a revisit-based R² ceiling for each. PySR evaluates the winner on a reserved test segment.

The search loads a `BrainNeuronData` recording from `data/processed`. Each step returns the transformed activity with aligned frame and node annotations. See the [data loading example](data/README.md).

## Run a search

Set `INTERN_API_KEY` in the environment or in the project's `.env` file, then run the following command from the repository root.

```bash
scripts/261128搜索.sh
```

The defaults use four reproducibly sampled nodes and the first 16,384 frames. The first 75% of frames form the training segment, followed by a 256-frame gap and a held-out test segment. Round zero compares the identity, one node, the node mean and a fixed causal narrowband filter applied to that mean. Intern-S2 then proposes three candidates per round for 50 rounds. Use `--rounds 3` for a short search or `--rounds 0` for a local baseline comparison including PySR. The default operations can be replayed causally in the same coordinates on a new segment.

Read the final terminal output or `summary.txt` in the run directory. It compares the formula's held-out squared error with always guessing the training mean increment, reports the score of a simple affine fit, and identifies candidates whose supported conditional ceilings could help allocate search time. When the winner uses a narrowband filter, the same frozen formulas are also scored on eight synchronized shuffles of the raw test frames, replaying the same filter. Shuffles stay within continuous runs and annotated states.

Each run creates a directory under `results/scripts/261128搜索/`. `result.json` contains the candidates' training scores and ceilings. `best.json` contains the winner's steps. `best_metrics.json` freezes its training audit before recording the formulas, held-out scores, baselines and controls.

Each round reports an empirical floor from explicit constant and affine formulas fitted on earlier training blocks. The final `pysr.formula_floor` in `best_metrics.json` compares the actual held-out scores of the frozen constant, affine and PySR formulas. Their best attained score lower-bounds the best formula on those same rows. The separate approximate one-sided 95% population lower limit uses spaced time blocks, adjusts for comparing the three witnesses and assumes representative, weakly dependent blocks. For a specific PySR grammar or budget, use the PySR witness itself. [Mathematical note](notes/261130显式公式能达到的R2下界.md)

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
