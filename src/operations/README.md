# 神经活动预处理

`BrainNeuronData` 将 `(时间, 节点)` 活动矩阵与逐节点的 `node_info`、逐帧的 `time_info` 放在一起。内置变换接收记录并返回具有相同接口的记录。`segments` 给出当前矩阵中各个连续片段的切片。数值变换也支持直接传入 NumPy 数组。

## 组合示例

从原始记录选出所有 REM 帧，再分别平滑各段。下面的函数调用和搜索步骤等价。

```python
from src.core import load_brain_neuron_data
from src.operations import smooth, state_slices
from src.search import build_processor

recording = load_brain_neuron_data("data/processed")
rem = smooth(state_slices(recording, "REM"), sigma=2)

steps = [{"op": "state_slices", "state": "REM"}, {"op": "smooth", "sigma": 2}]
rem = build_processor(steps)(recording)
lengths = [s.stop - s.start for s in rem.segments]
```

状态标签默认来自 `time_info["stimuli"]`，其他数据集可用 `column` 指定列名。结果保留原始帧索引。状态缺席时返回零帧记录，搜索会记录该候选无法评分。平滑、窄带滤波、标准化和去趋势在各段内独立计算，PCA 用全部保留帧拟合共享坐标。

| 操作 | 用法与输出 |
|---|---|
| 节点抽样 | `sample_nodes(recording, count=128, seed=7)` 同步抽取活动列和 `node_info` 行。单独需要索引时可用 `sample_node_indices`。 |
| 空间分箱 | `{"op":"spatial_bins","bins":[4,6]}` 在当前节点的坐标范围内划分 4 × 6 个等宽格子，每个非空格返回一条均值轨迹。默认读取 `node_info` 中的 `coords_2d_x`、`coords_2d_y`，可用 `x_col`、`y_col` 指定其他列。输出节点表以格子编号为索引，两列坐标为格内节点的平均位置。单独计算每个节点的格子编号可用 `spatial_bin_ids(xy, bins)`。 |
| 活动相似分组 | `activity_group_mean(x, n_groups=8, seed=7)` 按活动聚类并返回各组的均值轨迹。也可以分步计算，`groups = activity_groups(x[::64], n_groups=8, seed=7)`，用抽取帧上的标准化轨迹做 MiniBatchKMeans，再用 `group_mean(x, groups)` 对所有帧取均值。 |
| 按标签平均 | `group_mean(recording, "acs")` 按 `node_info` 中的脑区缩写取平均，也可以直接传逐节点的标签数组。输出列按 `np.unique(labels)` 排列。 |
| 选时间或状态 | `recording.select_frames(slice(start, stop))` 按帧取左闭右开区间。`state_slices(recording, "Awake")` 保留清醒片段及其边界。 |
| 平滑与插值 | `smooth(x, sigma=2)` 的高斯核宽度以帧计。`interpolate(recording, time=None, new_time=grid)` 使用数值型帧索引，仅在片段覆盖的目标时刻插值。等间隔重采样会换算已有的采样率，不等间隔时采样率记为 `None`。标签沿用该时刻之前最近一帧的值，恰逢采样时刻则取该帧。 |
| 标准化与去趋势 | `zscore(x)` 逐节点沿时间标准化。`detrend(x, time=t)` 拟合并减去线性趋势，`detrend(x, time=t, tau=30)` 拟合并减去常数加单指数衰减。`tau` 与 `t` 同单位，省略 `time` 时以帧计。 |
| 全节点均值 | `node_mean(x)` 在每帧等权平均当前输入的所有节点，输出为 `(T, 1)`。 |
| 因果窄带 | `causal_narrowband(x, period=32, half_life=16, stages=2)` 逐节点串联复数滤波级，周期和半衰期均以帧计。输出为 `(T, 2*N)`，先排实部，再排虚部。每个连续片段单独初始化。 |

例如，先做 `spatial_bins` 再做 `pca`，可以对各格子的平均活动降维。交换顺序后，主成分缺少空间坐标，搜索会记录所缺的列并跳过该候选。按标签分组、按状态筛选和指定时间列的操作也从当前记录读取相应的列。

搜索时可串联 `node_mean` 与 `causal_narrowband`。用 `--evaluator WeightedEvaluator --weights '{"increment_r2":1}'` 按当前状态对下一帧增量的解释率排名。评分针对处理后输出的全部坐标。小规模搜索可指定 `--nodes 16 --frames 2048`，使用全记录时指定 `--nodes all --frames all`。

`build_processor(steps, operation_timeout=60)` 给每一步独立计时，包括计算和返回输出；超时会终止该步的 Linux 工作进程并抛出 `OperationTimeout`。单独运行带时限的操作可用 `from src.operations import run_operation`，例如 `run_operation(smooth, recording, sigma=2, timeout=10)`。

大矩阵在 CuPy 和 CUDA 可用时会加速活动聚类、PCA、平滑、标准化、去趋势、插值和因果窄带滤波。活动聚类沿用小批量训练、低计数中心重分配和早停规则。接近并列的距离按 scikit-learn 的规则重算。设备不可用或显存不足时使用 CPU。

## 新增搜索操作

在 `src/operations` 的公开模块或子包中定义函数。第一个位置参数接收记录，其余参数由 JSON 步骤按名称传入。逐帧运算可以沿用原有元数据，需要相邻帧的运算使用 `data.map_segments`。例如下面的缩放也支持直接传入数组。

```python
from .utils import recording_operation

@recording_operation
def scale(data, *, factor=1):
    """Multiply each activity value by a constant."""
    return data.with_data(data.data * factor)
```

下次启动搜索时，`scale` 会自动进入 `OPERATIONS`、命令行选项和模型的操作目录。函数的签名和文档字符串会传给模型。

辅助函数可用下划线开头，或用 `from src.operations import operation_helper` 导入的 `@operation_helper` 标记。搜索默认使用所有发现的变换，也可用 `--operations sample_nodes smooth` 限定可选操作。
