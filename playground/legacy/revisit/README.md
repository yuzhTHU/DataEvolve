# 复访约束与噪声外推的早期实验

## 达到目标 R² 所需的平滑尺度

`from playground.legacy.revisit.lipschitz import lipschitz_slope_interval` 后，可调用 `lipschitz_slope_interval(x, y, target_r2=0.55)`。输入是固定评分点及对应的标量或向量标签。返回值的 `lower`、`upper` 夹住达到该样本 R² 所需的最小无量纲 Lipschitz 常数；乘以 `y_scale / x_scale` 得原始单位下的斜率。容许的斜率低于下端时，所有符合该限制的方程都达不到目标；高于上端时，存在一个符合限制的函数可以达到目标。要证明一个简短公式能达到多少，需要给出公式并实际计分。

实现逐一检查点对，内存消耗随评分点数平方增长，适用于已选定的一批评分点。既有 `state_increment_r2` 使用邻居内部的散布，可能高于或低于一个已知公式的得分。窄带数据的复算、总体噪声上限、曲率约束和假设见[研究笔记](../../../notes/261129符号回归的平滑尺度与R2上界.md)。

### 用历史复访校准空间尺度

`playground.legacy.revisit.calibrate_support(x_train, y_train)` 从隔开的时间块中估计复访覆盖率和局部均值随距离的变化，返回支持半径、选定半径和连续距离壳层的响应幅度。对远期状态，`query_support` 计算同一半径内的双折复访数。可在受支持行上用 `make_modulus` 和 `epsilon_ceiling` 计算逐对约束下的最优 R² 区间，用 `audit_witness` 检查已知公式，或用 `rms_ceiling` 检验嵌套方格内的均方变化约束。全段分母、未覆盖行的处理和五方案反例见[实验笔记](../../../notes/261129多尺度复访与R2上界.md)。

### 从零距离半变差估计不可约噪声

对一个连续时段的配对数组 `x, y`，用 `playground.legacy.revisit.gather_shells(x, y)` 缓存每个锚点与隔开历史块的距离、观测数及响应半平方差。将结果交给 `fit_shells` 在有复访支持的连续壳层上外推到距离零。`block_jackknife(shells, y)` 删除相同时段内的锚点和伙伴，并重新选择壳层，给出对时间抽样波动的近似区间。跨坐标累加平方差，截距量纲为响应平方。五组真实时间序列中的误差、同一状态设计上的无噪声对照、未解析的小尺度信号和适用条件见[实验笔记](../../../notes/261129复访壳层外推不可约噪声.md)。

### 用异时段复访决定趋势扣除比例

`playground.legacy.revisit.gated_local_trend(x_pilot, y_pilot, x_query)` 在 pilot 的四个隔离验证段上测量邻域预测技能，返回每个查询状态的收缩权重及对应的预测。`agreement_local_trend` 用四个分开时段学到的局部场在同一点的向量一致性确定局部权重，并用跨时段预测技能限制权重。两者只接受查询状态，不需要查询标签。`trend_gate_jackknife` 可对三壳噪声外推做配对删组，包含趋势与权重重训。适用范围、五方案与有真值的正反对照见[实验笔记](../../../notes/261129数据决定趋势扣除比例.md)。
