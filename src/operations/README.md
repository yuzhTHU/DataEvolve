# 神经活动预处理

输入采用 `data/processed/data.npy` 的布局 `(时间, 节点)`。每个变换接收有限实数矩阵，返回新矩阵。节点索引、分组标签和时间切片可以重复用于同一记录的活动和元数据。依赖为 NumPy、SciPy 和 scikit-learn。

## 组合示例

在项目根目录运行。先对同一空间格内的节点取均值并提取三个共享主成分，再分别平滑每个连续 REM 片段。

```python
from pathlib import Path

import numpy as np
from src.operations import do_pca, group_mean, smooth, spatial_bins, state_slices, zscore

root = Path("data/processed")
x = np.load(root / "data.npy", mmap_mode="r")
xy = np.loadtxt(root / "node_info.csv", delimiter=",", skiprows=1,
                usecols=(-2, -1), quotechar='"')
states = np.loadtxt(root / "time_info.csv", delimiter=",", skiprows=1, usecols=1, dtype=str)

groups = spatial_bins(xy, bins=(8, 8))
pcs = do_pca(zscore(group_mean(x, groups)), n_components=3)
rem = [smooth(pcs[s], sigma=2) for s in state_slices(states, "REM")]
```

| 操作 | 用法与输出 |
|---|---|
| 节点抽样 | `idx = sample_node_indices(x.shape[1], 128, seed=7)`，用 `x[:, idx]` 和 `xy[idx]` 同步抽取活动和坐标。 |
| 活动相似分组 | `groups = activity_groups(x[::64], n_groups=8, seed=7)`，用抽取帧上的标准化轨迹做 MiniBatchKMeans，再用 `group_mean(x, groups)` 对所有帧取均值。 |
| 按标签平均 | `group_mean(x, labels)` 同样接受脑区名称。输出列按 `np.unique(labels)` 排列，只包含有节点的组。 |
| 选时间或状态 | `x[start:stop]` 按帧取左闭右开区间。`state_slices(states, "Awake")` 为每个连续片段返回一个切片，滤波和插值可逐段进行。 |
| 平滑与插值 | `smooth(x, sigma=2)` 的高斯核宽度以帧计。`interpolate(x, time, new_time)` 使用严格递增的时间坐标，在原时间范围内线性插值。 |
| 标准化与去趋势 | `zscore(x)` 逐节点沿时间标准化。`detrend(x, time=t)` 拟合并减去线性趋势，`detrend(x, time=t, tau=30)` 拟合并减去常数加单指数衰减。`tau` 与 `t` 同单位，省略 `time` 时以帧计。 |
