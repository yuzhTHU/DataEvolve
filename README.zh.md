# DataEvolve

[English](README.md)

DataEvolve 为神经活动数据搜索预处理方案，目标是找到当前状态能预测下一帧增量的表示。默认搜索用训练段内的跨时段预测 R² 排序，同时估计每个候选的复访 R² 上界。最佳方案再交给 PySR，在预留的测试段上核对。

搜索从 `data/processed` 加载 `BrainNeuronData`。每一步都返回处理后的活动矩阵及与其对齐的帧、节点元数据。用法见[数据加载示例](data/README.md)。

## 运行搜索

在环境变量或项目根目录的 `.env` 中设置 `INTERN_API_KEY`，从项目根目录启动搜索。

```bash
scripts/261128搜索.sh
```

默认使用全部帧，节点超过 512 个时按种子 0 抽取 512 个。添加 `--nodes all` 可使用全部节点。前 75% 的帧用于训练，再跳过 256 帧，其余帧留作测试。起点评估比较原样输入、单节点、节点均值及均值经过固定因果窄带滤波的方案。随后 Intern-S2 提议 50 轮、每轮 3 个候选。默认允许的操作能以相同坐标在新时段因果重放。

若只想用少量数据在本地比较起点，可以运行以下命令。去掉 `--no-pysr` 会为胜出方案增加 PySR 留出验证。`--rounds 0` 跳过模型提案，只有显式选择 `LLMEvaluator` 才会调用语言模型评审。

```bash
scripts/261128搜索.sh --frames 16384 --nodes 4 --rounds 0 --no-pysr
```

终端每轮用一行报告进度，并标出刷新最佳成绩的方案。默认复访搜索的排名依据是**训练段内跨时段预测 R²**。最终的 **PySR 测试 R²** 衡量冻结公式在留出时段的表现。其他研究目标可用 `--evaluator` 切换。`KaplanGlassEvaluator` 衡量轨迹复访同一区域时的方向一致性，`WeightedEvaluator` 用 `--weights` 组合数值指标，`LLMEvaluator` 在 Kaplan–Glass 评分上附加模型评审，评审权重默认为 0。

**复访搜索结束后可在运行目录的 `summary.txt` 阅读完整结论。** 报告给出 PySR 相对训练均值减少了多少测试平方误差、表现最好的低阶多项式比线性公式多得或少得多少 R²，以及哪些方案具有可供筛查的条件上界。如果胜出方案含窄带滤波，还会将原始测试帧在连续片段内按状态同步打乱 8 次，重新执行相同滤波，用冻结的 PySR 公式评分。对照反映时间顺序被打乱后仍能预测多少。

每次运行在 `results/scripts/261128搜索/` 下新建目录。操作细节和诊断消息默认写入 `run.log`，也可用 `--log-level DEBUG` 在终端查看。`result.json` 保存候选成绩和失败原因，`best.json` 保存最佳方案的步骤。复访搜索在打开留出测试段前将训练诊断锁定在 `best_metrics.json`，验证后再写入各坐标的公式、测试分数、基线和对照。

按 Ctrl+C 会以退出码 130 结束。已评完的候选和失败原因保存在 `result.json`，有有效方案时也会保存 `best.json`。若中断发生在 PySR 验证期间，训练报告仍在 `best_metrics.json`。搜索或留出验证失败时退出码为 1，具体原因见 `run.log`。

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
