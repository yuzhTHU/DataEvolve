# DataEvolve

[English](README.md)

DataEvolve 的目标是找到合适的数据预处理方案，从原始数据中提取出可预测的表示，即可根据当前状态预测下一帧增量。

## 运行搜索

在环境变量或项目根目录的 `.env` 中设置 `INTERN_API_KEY`，从项目根目录启动搜索。

```bash
scripts/261128搜索.sh
```

每次运行在 `results/scripts/261128搜索/` 下新建目录。操作细节和诊断消息默认写入 `run.log`。`result.json` 保存候选成绩和失败原因，`best.json` 保存最佳方案的步骤。

按 Ctrl+C 会以退出码 130 结束。已评完的候选和失败原因保存在 `result.json`，有有效方案时也会保存 `best.json`。

要看**明确公式已经做到的 R²**，查看 `best_metrics.json` 的 `pysr.formula_floor`。默认在同一留出段比较训练均值、线性公式、含交互项的二次和三次多项式，以及 PySR。这五种预测都在训练时冻结。最高实测 R² 给出这批样本上最佳公式的下界，只需所讨论的公式集合包含得分最高的那条。用 `--formula-degree 1` 可将 PySR 的对照限于常数和线性公式，用 `2` 可再加二次式。搜索过程中也会在训练段内审核这些简单公式。另用间隔时间块估计名义 95% 单侧总体下限，对预先声明的所有公式一起校正，包括未能拟合的阶数。其解释依赖时段有代表性、块间依赖较弱。本次 PySR 实际达到的成绩见 `witnesses.pysr`。[证明笔记](notes/261130显式公式能达到的R2下界.md)

默认每个输出坐标给 PySR 30 秒搜索时间，另计 Julia 启动和编译。`--pysr-seconds` 调整预算，`--pysr-options '{"maxsize":40,"niterations":200}'` 等参数可调整搜索空间。`--pysr-python` 可指定已有 PySR/Julia 环境的 Python。

## 代码结构

搜索使用的评分函数见[指标说明](src/metrics/README.md)。要对给定训练状态和增量评估可预测 R²，可从 `src.metrics` 导入 `assess_revisit_ceiling`。[训练复访指标实现](src/metrics/predictability/)

早期壳层外推、窄带 PySR 对照和原生测速程序归档在 [playground/legacy](playground/legacy/README.md)。复访指标的 [Lean 证明工程](notes/261130复访可预测性指标的Lean证明/) 与研究笔记放在一起。

```mermaid
flowchart TD
    A["scripts/*.sh\n（脚本入口）"] --> B["scripts/*.py\n（实验脚本）"]
    B --> C["src/search/evolve.py\n（搜索循环）"]
    C --> D["src/api/\n（LLM API）"]
    C --> E["src/operations/\n（原语）"]
    C --> F["src/evaluator/\n（评分器）"]
    F --> G["src/metrics/\n（指标）"]
```
