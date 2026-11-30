# DataEvolve

[English](README.md)

DataEvolve 为神经活动数据搜索预处理方案，目标是找到当前状态能预测下一帧增量的表示。默认搜索用训练段内的跨时段预测 R² 排序，同时估计每个候选的复访 R² 上界。最佳方案再交给 PySR，在预留的测试段上核对。

搜索从 `data/processed` 加载 `BrainNeuronData`。每一步都返回处理后的活动矩阵及与其对齐的帧、节点元数据。用法见[数据加载示例](data/README.md)。

## 运行搜索

在环境变量或项目根目录的 `.env` 中设置 `INTERN_API_KEY`，从项目根目录启动搜索。

```bash
scripts/261128搜索.sh
```

默认从前 16,384 帧中使用种子 0 抽取的 4 个节点，取前 75% 为训练段，再跳过 256 帧留出测试段。第 0 轮比较原样输入与节点均值，之后由 Intern-S2 提议 50 轮、每轮 3 个候选。用 `--rounds 3` 可做短跑，`--rounds 0` 可以在本地完成起点比较和 PySR 对照。默认候选操作能以相同坐标在新时段因果重放。窄带滤波本身可以产生易预测的振荡，因此分数描述的是**处理后**的动力学。

每次运行在 `results/scripts/261128搜索/` 下新建目录。`result.json` 记录每个候选的跨时段预测 R² 和上界，`best.json` 保存最佳方案。`best_metrics.json` 先锁定训练结果，再记录每个增量坐标的公式、合并的测试 R² 以及“上界减测试 R²”。正差表示公式分数低于上界。若 `training.ceiling.status` 为 `supported`，可解读保守上界；其余状态的保守上界回退到 1。一次有限预算的 PySR 运行只能给出它实际找到的分数。

默认每个输出坐标给 PySR 30 秒搜索时间，另计 Julia 启动和编译。`--pysr-seconds` 调整预算，`--pysr-options '{"maxsize":40,"niterations":200}'` 等参数可调整搜索空间。`--pysr-python` 可指定已有 PySR/Julia 环境的 Python。`--no-pysr` 只做训练段搜索。原有评分方式可用 `--evaluator KaplanGlassEvaluator` 等参数选择。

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
