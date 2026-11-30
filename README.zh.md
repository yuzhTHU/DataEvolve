# DataEvolve

[English](README.md)

DataEvolve 为神经活动数据搜索预处理方案，目标是找到当前状态能预测下一帧增量的表示。默认搜索用训练段内的跨时段预测 R² 排序，同时估计每个候选的复访 R² 上界。最佳方案再交给 PySR，在预留的测试段上核对。

搜索从 `data/processed` 加载 `BrainNeuronData`。每一步都返回处理后的活动矩阵及与其对齐的帧、节点元数据。用法见[数据加载示例](data/README.md)。

## 运行搜索

在环境变量或项目根目录的 `.env` 中设置 `INTERN_API_KEY`，从项目根目录启动搜索。

```bash
scripts/261128搜索.sh
```

默认从前 16,384 帧中使用种子 0 抽取的 4 个节点，取前 75% 为训练段，再跳过 256 帧留出测试段。第 0 轮比较原样输入、单节点、节点均值，以及先取均值再做固定因果窄带滤波的参考方案。之后由 Intern-S2 提议 50 轮、每轮 3 个候选。`--rounds 3` 可做短跑，`--rounds 0` 可在本地完成起点比较和 PySR 对照。默认操作能以相同坐标在新时段因果重放。

**先看终端最后的结论，或本次运行目录下的 `summary.txt`。** 它会回答三个问题：PySR 比“每次猜训练段的平均增量”少了多少测试平方误差？简单的线性公式能达到多少？有哪些方案得到足够低的条件上界，可以少花时间搜索？只有复访检查支持的上界才用于这项筛查。如果胜出方案含窄带滤波，还会将原始测试帧在连续片段内按状态同步打乱 8 次，重新执行相同滤波，用冻结的公式评分。对照反映时间顺序被打乱后仍能预测多少。

每次运行在 `results/scripts/261128搜索/` 下新建目录。`result.json` 记录每个候选的训练结果，`best.json` 保存最佳方案。`best_metrics.json` 在打开留出测试段前锁定训练诊断，再记录各坐标的公式、测试分数、基线和对照。

每轮还会显示**明确公式已经做到的 R²**。常数和线性公式在训练前半拟合，在后半隔开的审核块打分，这个数只约束同一批样本上的最佳公式。最后在完整留出段比较预先约定的常数、线性和 PySR 公式，并保存每个公式及其分数至 `best_metrics.json` 的 `pysr.formula_floor`。另用间隔时间块估计名义 95% 单侧总体下限，同时校正三式比较；其解释依赖时段有代表性、块间依赖较弱。若只关心特定 PySR 运算符或复杂度预算，请看 `witnesses.pysr`。可达下界的数学依据见[证明笔记](notes/261130显式公式能达到的R2下界.md)。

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
