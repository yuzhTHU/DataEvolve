# DataEvolve

[English](README.md)

DataEvolve 为神经活动数据搜索预处理方案，目标是找到更易预测、适合后续符号回归的动力学。搜索先给原始数据评分，再由 Intern-S2 组合平滑、PCA 等操作，根据每轮的 Kaplan–Glass 得分提出下一批候选。

搜索从 `data/processed` 加载 `BrainNeuronData`。每一步都返回处理后的活动矩阵及与其对齐的帧、节点元数据。用法见[数据加载示例](data/README.md)。

## 运行搜索

在环境变量或项目根目录的 `.env` 中设置 `INTERN_API_KEY`，从项目根目录启动搜索。

```bash
venv/bin/python scripts/261128搜索.py
```

搜索评分和最佳方案报告默认给每个指标 60 秒。追加 `--metric-timeout 10` 可改为每项 10 秒，超时原因会写入运行结果。

每次运行在 `results/scripts/261128搜索/` 下新建目录。`best.json` 保存最佳方案的步骤，`result.json` 保存候选方案及其评分。

## 代码结构

```mermaid
flowchart TD
    A["scripts/*.sh\n（脚本入口）"] --> B["scripts/*.py\n（实验脚本）"]
    B --> C["src/search/evolve.py\n（搜索循环）"]
    C --> D["src/api/\n（LLM API）"]
    C --> E["src/operations/\n（原语）"]
    C --> F["src/evaluator/\n（评分器）"]
    F --> G["src/metrics/\n（指标）"]
```
