# DataEvolve

[简体中文](README.zh.md)

DataEvolve searches for preprocessing steps that make neural activity more predictable for downstream symbolic regression. It first scores the unmodified data. Intern-S2 then proposes combinations of operations such as smoothing and PCA, using Kaplan–Glass scores from earlier rounds to guide the search.

## Run a search

Set `INTERN_API_KEY` in the environment or in the project's `.env` file, then run the following command from the repository root.

```bash
venv/bin/python scripts/261128搜索.py
```

By default, the search uses the first 2,048 frames and 16 sampled nodes from `data/processed/data.npy` (time × nodes). Use `--rounds 0` to score only the starting point or `--help` to see all options.

Each run creates a directory under `results/scripts/261128搜索/`. Open `best.json` for the winning steps and `result.json` for the scores of all evaluated candidates.
