# 动力学与信息量指标

每次传入一段等间隔、连续的活动记录，形状为 `(时间, 变量)`，单通道也可传一维数组。指标沿用输入的坐标与量纲。`lag`、`delay` 和 `theiler` 以帧计，`dt` 是单帧时长。对 `selected = state_slices(recording, "REM")` 手动计算指标时，用 `metric(selected.data[s])` 分别处理 `selected.segments` 中的每个片段。搜索评分器自动逐段计算，按各段帧数加权平均。若某段的目标分数未定义，汇总分数也未定义。

## 组合示例

要问“最佳公式至少能达到多少 R²”，可以传入已按时间分好的状态与增量。下例只用训练段拟合训练均值、线性公式和含交互项的二、三次多项式。返回值记录各式在留出段的实际分数，以及用间隔时间块估计的总体下限。允许的公式集合只需包含取得下界的公式。对单条已冻结的自定义公式，也可以直接调用 `formula_r2_bound(y_test, prediction, block=256)`。

```python
from src.metrics import explicit_formula_floor

floor = explicit_formula_floor(x_train, y_train, x_test, y_test, block=256)
print(floor["empirical_lower"], floor["witnesses"][floor["empirical_witness"]]["formula"])
print(floor["population_lower"])  # 块数不足或不确定性无法估计时为 None
```

比较 `witnesses.affine` 与 `witnesses.chebyshev2`、`witnesses.chebyshev3` 的 `empirical_r2`，即可看出在同一留出段加曲率和交互项有没有收益。`formula_degree` 是最高总次数，可设为 1、2 或默认的 3。两个多项式用训练取值范围缩放输入，按总次数展开切比雪夫基，再做最小二乘拟合。训练样本过少、设计矩阵秩不足或超过计算预算时，相应阶数缺席，`empirical_r2` 为 `None`。总体下限仍按预先声明的公式数校正。

要判断高分在多大程度上依赖原始时序，可以用 `scripts/261201白噪声可预测性对照.sh --search-run <运行目录>` 对胜出流程做白噪声对照。在原始输入处生成替代数据，再重算训练复访、近邻增量和留出公式分数。`comparison.json` 并列给出真实分数、白噪声中位数及实测范围。[实验结果及白噪声的理论基准](../../notes/261201白噪声经过同一流程后有多可预测.md)

```python
import numpy as np
from src.metrics import kaplan_glass, prediction_errors, spectral_entropy, surrogate_test, wayland

phase = 2 * np.pi * np.arange(512) / 32
x = np.column_stack((np.cos(phase), np.sin(phase)))
x += np.random.default_rng(7).normal(0, 0.05, x.shape)
forecast = prediction_errors(x[:384], x[384:], lag=4)
direction = kaplan_glass(x, bins=5)
information = spectral_entropy(x)
control = surrogate_test(x, lambda y: wayland(y, lag=4, theiler=10),
                         alternative="less", n_surrogates=19, seed=7)
```

`forecast["skill"]` 大于零表示类比预测优于“保持当前值”。`information` 衡量功率分散在多少频率上，常量和能量集中在单个傅里叶频点的周期信号均接近零。两项可分别用于候选排序和筛选。对独立测试块做预测时，PCA、标准化等需要拟合的操作也应只在训练块估计参数。

## 运行时限

搜索和最佳方案报告在 Linux 子进程中运行每个指标。每个连续片段上的每项指标独享 `--metric-timeout` 指定的秒数（默认 60），整个方案的模型评审也有一次独立时限。超时会终止并回收工作进程。报告将该项记为 `null`，并在 `errors` 中记录原因，继续计算其余指标。参与目标计算的项超时会使候选分数未定义，权重为零的项超时仍保留数值目标。时限从指标启动开始，候选的预处理在此之前执行。

在 Python 中可向 evaluator 或 `metric_report` 传入 `metric_timeout=10`。直接调用单项指标时可用 `run_metric(kaplan_glass, x, bins=4, timeout=10)`，超时抛出 `MetricTimeout`。这两个名字均从 `src.metrics` 导入。

## 全量评分加速

`spectral_entropy` 分批对节点做双精度 FFT，再按频点汇总所有节点的功率。`increment_r2` 和 `wayland` 在宽矩阵上分块计算所有指定查询与近邻库之间的双精度欧氏距离。有可能并列的查询沿用原 `cKDTree` 的选点顺序。默认采样、时间排除及邻居间隔规则均沿用各指标的定义。

CUDA 12 机器可运行 `venv/bin/python -m pip install cupy-cuda12x` 启用大型计算的 GPU 加速，搜索和最佳方案报告会自动使用它。GPU 或显存不可用时会使用 CPU。10 秒是本机 RTX 4090 在本仓库完整记录上的实测目标。复测命令为 `bash scripts/261128三项指标测速.sh`。

## 指标接口

| 笔记项目 | 函数与读数 |
|---|---|
| 1 方向一致性 | `kaplan_glass(x, bins=8)` 对完整穿越格子的单位方向取平均，再按访问次数加权。只统计至少被访问两次的格子，分数越高表示方向越一致。[Kaplan–Glass](https://dtkaplan.github.io/www/coarse-grained_1993.pdf) |
| 2 平移误差 | `wayland(x, lag=2)` 返回各中心的相对位移离散度中位数，越小表示相邻状态的位移越接近。平均位移为零且有分散时误差为无穷大。[Wayland 等](https://doi.org/10.1103/PhysRevLett.70.580) |
| 3 连续性 | `pecora_continuity(x, epsilon=0.2, delta=0.3)` 固定未来状态的半径，将当前邻域缩至所有邻点的未来都在球内。返回二项基准校正后的平均置信统计量，范围为 0 到 1。`delta` 是可选的输入半径上限。[Pecora 等](https://doi.org/10.1103/PhysRevE.52.3420) |
| 4 样本外预测 | `prediction_errors(train, test, lag=2)` 返回近邻 RMSE、持续性基线 RMSE 和相对技能 `1 − MSE/MSE_persistence`。只传一个片段时，前 70% 训练，后 30% 测试。 |
| 4 一步增量预测 | `increment_r2(x)` 在同一连续段用当前状态匹配近邻，平均近邻的一帧增量。以评分时刻各坐标自己的平均增量为基准，汇总计算 R²。默认最多 3,072 个候选、768 个评分时刻、8 个近邻，原点排除 96 帧，近邻两两相隔超过 40 帧。`max_points=None` 使用全部有后继的时刻。 |
| 5 延迟嵌入 | `delay_embed(x, dimension=3, delay=2)` 将当前和过去的状态并排。`false_nearest_neighbors(x, dimension=3)` 返回再加一层延迟后被判为假近邻的比例。 |
| 6 替代检验 | `surrogate(x, method="ft")` 采用多通道共享随机相位，保留各通道频谱和通道间交叉谱。`"aaft"`、`"iaaft"` 精确保留各通道取值分布，频谱为近似匹配。`surrogate_test` 对任一标量统计量给出有方向的秩检验和所有对照值，相对浮点舍入误差内的结果计为并列。[Schreiber 与 Schmitz](https://www3.fi.mdp.edu.ar/fc3/SisDin2009/books/tisean/docs/surropaper/Surrogates.html) |
| 7 轨迹分离 | `divergence_curve(x, max_lag=20)` 返回逐帧平均对数距离。`lyapunov_exponent(x, fit=(2, 8), dt=...)` 在指定闭区间拟合斜率。`finite_size_lyapunov(x, (low, high), max_lag=...)` 跟踪初距在该范围内的点对，报告首次达到起始距离指定倍数的指数、点对数和越界数。观察期内仍有点对未越界时指数为 `NaN`。[Rosenstein 等](https://doi.org/10.1016/0167-2789%2893%2990009-P) |
| 8 关联维数 | `correlation_sum(x, radii)` 返回有效点对中距离小于等于各半径的比例。`correlation_dimension(x, radii)` 只在给定半径范围拟合双对数斜率，可用不同的延迟维数重复计算。 |
| 9 信息量 | `state_entropy(x, bins=8)` 给出联合网格占用熵（bit）。`conditional_entropy(x, history=2, delay=1, dt=...)` 给出匹配窗口上的条件熵率。`spectral_entropy(x)` 给出各通道总功率谱的归一化熵。 |
| 10 递归分析 | `recurrence_stats(x, epsilon=0.2)` 返回递归率 `rate` 和属于足够长对角线的递归点比例 `determinism`。逐条对角线计算，耗时随片段长度平方增长。 |
| 11 Markov 一致性 | `markov_error(x, bins=6, lag=2)` 使用同一批三元组估计前后两步转移，返回合成转移与直接两步转移的加权总变差，越小表示越一致。 |
| 12 增量与路径粗糙度 | `structure_function(x, [1, 2, 4])` 返回各延迟的平均平方位移。`quadratic_variation(x, lag=2)` 返回非重叠增量的外积之和。 |
| 13–14 局部条件矩 | `conditional_moments(train, points, lag=2, dt=...)` 按查询点返回漂移、中心化协方差率和逐分量的原始四阶系数。四阶量为 `E[Δx⁴]/(24h)`，宜比较多个 `h = lag × dt`。单个有限延迟上的正值也可见于连续扩散。[Siegert 等](https://arxiv.org/abs/cond-mat/9803250) |
| 15 创新残差 | `innovation_residuals(train, test, lag=2)` 用训练块的局部协方差白化测试块的非重叠增量。`residual_correlations(r, lag=1)` 分别返回残差和平方残差的逐变量滞后相关。 |

近邻检验在同一轨迹内排除 `|i−j| ≤ theiler` 的参考点与邻点组合。`max_points=None` 使用全部合格参考点，设置上限时按固定种子抽取参考点，近邻库仍使用全部合格帧。网格的 `bins` 是每个变量在自身取值范围内的等宽箱数。若大多数历史符号只出现一次，经验条件熵会偏低。邻域、网格和尺度区间可作为函数参数扫描。数据不足以定义分数时会返回 `NaN`，例如没有重复穿越的 Kaplan–Glass 或持续性误差为零的相对技能。非法参数和无法构造的时间窗口会抛出 `ValueError`。

## 最佳方案的状态可预测性

搜索收尾在完整最佳输出上运行 `state_increment_r2`，估计仅凭当前状态最多可解释的增量方差比例。它以均匀抽取的时刻为参考，按状态找时间上分开的近邻，用各近邻组的一步增量样本方差估计条件方差，再除以参考时刻上的总增量方差。增量留在各自的连续片段内，邻居可以来自不同片段。这个诊断随 `--metric-timeout` 限时，写入 `best_metrics.json` 的 `state_increment_r2`，同时在日志最后给出操作链和结论。

使用 `--evaluator WeightedEvaluator --weights '{"state_increment_r2":1}'` 可按该指标搜索。每次评分只计算点估计。记录有多个片段时，近邻库覆盖整个输出，增量留在各自片段内。

`r2` 和区间端点约束到 [0, 1]，`raw_r2` 保留未截断估计。日志采用 0.10、0.30、0.60 作为展示分界，依次对应几乎无、低、中、高可预测性。近似 95% 区间使用连续时间块的百分位 bootstrap，条件是预处理方案、近邻库和近邻匹配固定。区间反映参考时刻的采样波动。近邻有限半径、库估计和方案筛选都会带来额外不确定性。区块不足时 `ci95` 为 `null`。报告的 `relative_median_radius` 是最远入选近邻距离的中位数，除以参考状态的均方离散半径，可用来理解当前估计的局域性。

## 用训练段复访估计可预测 R² 上限

`predictability/` 处理按时间排序的训练状态和目标。函数在隔开的时间块内选择有复访支持的空间尺度，再用另一组训练块检验由粗到细的外推和跨块预测误差。若预测一步增量，可直接用训练轨迹构造输入。

```python
from src.metrics import assess_revisit_ceiling

x, y = trajectory_train[:-1], trajectory_train[1:] - trajectory_train[:-1]
assessment = assess_revisit_ceiling(x, y)
print(assessment["status"], assessment["screened_upper"], assessment["conservative_upper"])
```

`conditional_upper` 假设比最细格更小的结构可解释的方差至多等于最后一次细分的增益。`screened_upper` 在藏层或跨块预测揭示矛盾、或者无法进行检验时回退到 1。`conservative_upper` 在藏层证据不足时也回退到 1。源码中保留了每项诊断的独立入口，证明与早期试验分别可查。[当前实现](predictability/) · [Lean 证明](../../notes/261130复访可预测性指标的Lean证明/) · [早期复访方法](../../playground/legacy/revisit/README.md)

## 模型评审

`llm_review(processor, evaluation, api=api, context="")` 接受预处理函数、步骤列表或方法描述，并结合已有数值指标请求一次模型评审。返回的 `score` 在 0 到 1 之间，`reason` 给出理由。

```python
from src.metrics import llm_review

review = llm_review([{"op": "node_mean"}], {"kaplan_glass": 0.72}, api=api)
```

## 搜索结束后的指标报告

搜索脚本重放最佳方案一次。运行目录的 `best_metrics.json` 中，`full` 包含完整输出上的四个原始指标值，`window` 包含其余诊断的标量、曲线和矩阵。窗口从首帧、首列开始，默认最多取 2048 帧和 16 个输出变量。`--diagnostic-frames` 和 `--diagnostic-variables` 均支持 `all`。`full_shape`、`window_shape` 记录实际形状。多个连续片段的报告在 `segments` 中分别记录每段的指标、诊断窗口和错误。顶层 `full` 按各段帧数汇总标量指标，模型对整个方案评审一次。

半径按窗口内各变量的方差之和的平方根缩放。预测与残差按时间顺序以 70% / 30% 划分，条件矩在测试块首帧估计。替代检验使用 Wayland 统计量的左尾 FT 检验。`parameters` 记录实际参数，时间单位为帧。未定义的数值记为 `null`，单项计算异常的原因见 `errors`。

`llm_review.score` 和 `llm_review.reason` 记录最佳方案的模型评审。若搜索时已经评审过该方案，报告沿用原评审。否则，脚本使用 `--api` 和 `--model` 指定的模型，提交最佳方案、搜索评分明细和完整输出上的标量指标。仅评估起点（`--rounds 0`）也会执行此步。API 不可用时，`llm_review` 为 `null`，原因记在 `errors.llm_review`。

报告自动发现 `src/metrics` 指标模块中定义的公开函数。例如，新增 `def activity_range(data)` 后，下次运行即可在 `window.activity_range` 看到结果。首个参数默认接收诊断窗口，也支持按参数名使用 `train`、`test`、`points`、`residuals` 和报告中的尺度参数。其他参数可设函数默认值。用 `@report_scope("full")` 标记可参与加权搜索的完整输出标量，用 `@report_scope(None)` 标记公开辅助函数（从 `src.metrics.registry` 导入）。接收状态与目标两个数组的复访上限由 Python 显式调用。发现器跳过 `predictability/`、`registry.py`、`runtime.py`、`utils.py` 以及私有和测试模块。
