# DataEvolve

[English](README.md)

DataEvolve 为神经活动数据搜索预处理方案，目标是找到更易预测、适合后续符号回归的动力学。搜索先给原始数据评分，再由 Intern-S2 组合平滑、PCA 等操作，根据每轮的 Kaplan–Glass 得分提出下一批候选。

## 运行搜索

在环境变量或项目根目录的 `.env` 中设置 `INTERN_API_KEY`，从项目根目录启动搜索。

```bash
venv/bin/python scripts/261128搜索.py
```

默认从 `data/processed/data.npy`（时间 × 节点）取前 2,048 个连续帧，抽取 16 个节点。加 `--rounds 0` 可只评估起点，加 `--help` 可查看全部参数。

每次运行在 `results/scripts/261128搜索/` 下新建目录。`best.json` 保存最佳方案的步骤，`result.json` 保存候选方案及其评分。

## 代码结构

```mermaid
flowchart TD
    A["scripts/*.sh（脚本入口）"] --> B["scripts/*.py（实验脚本）"]
    B --> C["src/search/evolve.py（搜索循环）"]
    C --> D["src/api/（LLM API）"]
    C --> E["src/operations/（数据处理原语）"]
    C --> F["src/evaluator/（评分器）"]
    F --> G["src/metrics/（指标）"]
```
