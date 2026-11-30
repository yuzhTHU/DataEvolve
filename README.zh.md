# DataEvolve

[English](README.md)

DataEvolve 为神经活动数据搜索预处理方案，目标是找到更易预测、适合后续符号回归的动力学。搜索先给原始数据评分，再由 Intern-S2 组合平滑、PCA 等操作，根据每轮的 Kaplan–Glass 得分提出下一批候选。

搜索从 `data/processed` 加载 `BrainNeuronData`。每一步都返回处理后的活动矩阵及与其对齐的帧、节点元数据。用法见[数据加载示例](data/README.md)。

## 运行搜索

在环境变量或项目根目录的 `.env` 中设置 `INTERN_API_KEY`，从项目根目录启动搜索。

```bash
venv/bin/python scripts/261128搜索.py
```

搜索和最佳方案报告默认给每个预处理步骤、每项指标各 60 秒。例如，`--operation-timeout 60 --metric-timeout 10` 给每步预处理 60 秒，每个连续片段的每项指标 10 秒。操作超时后，搜索记录操作名并继续下一个候选。

每次运行在 `results/scripts/261128搜索/` 下新建目录。`best.json` 保存最佳方案的步骤，`result.json` 保存候选方案及其评分。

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
