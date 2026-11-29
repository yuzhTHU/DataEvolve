# 动力学与信息量指标

每次传入一段等间隔、连续的活动记录，形状为 `(时间, 变量)`，单通道也可传一维数组。指标沿用输入的坐标与量纲。`lag`、`delay` 和 `theiler` 以帧计，`dt` 是单帧时长。对 `selected = state_slices(recording, "REM")` 手动计算指标时，用 `metric(selected.data[s])` 分别处理 `selected.segments` 中的每个片段。搜索评分器自动逐段计算，按各段帧数加权平均。若某段的目标分数未定义，汇总分数也未定义。

## 组合示例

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

## 达到目标 R² 所需的平滑尺度

`from src.metrics import lipschitz_slope_interval` 后，可调用 `lipschitz_slope_interval(x, y, target_r2=0.55)`。输入是固定评分点及对应的标量或向量标签。返回值的 `lower`、`upper` 夹住达到该样本 R² 所需的最小无量纲 Lipschitz 常数；乘以 `y_scale / x_scale` 得原始单位下的斜率。容许的斜率低于下端时，所有符合该限制的方程都达不到目标；高于上端时，存在一个符合限制的函数可以达到目标。要证明一个简短公式能达到多少，需要给出公式并实际计分。

实现逐一检查点对，内存消耗随评分点数平方增长，适用于已选定的一批评分点。既有 `state_increment_r2` 使用邻居内部的散布，可能高于或低于一个已知公式的得分。窄带数据的复算、总体噪声上限、曲率约束和假设见[研究笔记](../../notes/261129符号回归的平滑尺度与R2上界.md)。

### 用历史复访校准空间尺度

`src.metrics.revisit.calibrate_support(x_train, y_train)` 从隔开的时间块中估计复访覆盖率和局部均值随距离的变化，返回支持半径、选定半径和连续距离壳层的响应幅度。对远期状态，`query_support` 计算同一半径内的双折复访数。可在受支持行上用 `make_modulus` 和 `epsilon_ceiling` 计算逐对约束下的最优 R² 区间，用 `audit_witness` 检查已知公式，或用 `rms_ceiling` 检验嵌套方格内的均方变化约束。全段分母、未覆盖行的处理和五方案反例见[实验笔记](../../notes/261129多尺度复访与R2上界.md)。

### 从零距离半变差估计不可约噪声

对一个连续时段的配对数组 `x, y`，用 `src.metrics.revisit.gather_shells(x, y)` 缓存每个锚点与隔开历史块的距离、观测数及响应半平方差。将结果交给 `fit_shells` 在有复访支持的连续壳层上外推到距离零。`block_jackknife(shells, y)` 删除相同时段内的锚点和伙伴，并重新选择壳层，给出对时间抽样波动的近似区间。跨坐标累加平方差，截距量纲为响应平方。五组真实时间序列中的误差、同一状态设计上的无噪声对照、未解析的小尺度信号和适用条件见[实验笔记](../../notes/261129复访壳层外推不可约噪声.md)。

### 用异时段复访决定趋势扣除比例

`src.metrics.revisit.gated_local_trend(x_pilot, y_pilot, x_query)` 在 pilot 的四个隔离验证段上测量邻域预测技能，返回每个查询状态的收缩权重及对应的预测。`agreement_local_trend` 用四个分开时段学到的局部场在同一点的向量一致性确定局部权重，并用跨时段预测技能限制权重。两者只接受查询状态，不需要查询标签。`trend_gate_jackknife` 可对三壳噪声外推做配对删组，包含趋势与权重重训。适用范围、五方案与有真值的正反对照见[实验笔记](../../notes/261129数据决定趋势扣除比例.md)。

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

报告自动发现 `src/metrics` 指标模块中定义的公开函数。例如，新增 `def activity_range(data)` 后，下次运行即可在 `window.activity_range` 看到结果。首个参数默认接收诊断窗口，也支持按参数名使用 `train`、`test`、`points`、`residuals` 和报告中的尺度参数。其他参数可设函数默认值。用 `@report_scope("full")` 标记可参与加权搜索的完整输出标量，用 `@report_scope(None)` 标记公开辅助函数（从 `._discovery` 导入）。私有模块、测试模块以及 `utils.py`、`report.py` 中的函数不参与发现。
