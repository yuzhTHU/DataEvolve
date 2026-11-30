# 历史实验代码

| 目录 | 用途 |
|---|---|
| [revisit/](revisit/) | 早期邻域及壳层外推、跨时段去趋势、语法复杂度与斜率上界。 |
| [scripts/](scripts/) | 重放这些研究的日期脚本和对应的 shell 入口。 |
| [scripts/narrowband_sr/](scripts/narrowband_sr/) | 窄带及其它二维表示的历史 PySR 对照。准备数据、锁定预测、搜索公式并按验证段选式。 |
| [scripts/kg_benchmark/](scripts/kg_benchmark/) | Kaplan–Glass 包围盒计算的 C、CUDA 和 Rust 测速实现，由[全量指标测速启动器](scripts/261128全量指标测速.sh)编译。 |
| [tests/](tests/) | 对应历史算法和实验协议的回归测试。 |

从仓库根目录重放实验，例如 `bash playground/legacy/scripts/261129复访外推噪声.sh`。结果沿用 `results/scripts/<实验名>/`。精确多项式证书还依赖 python-flint，可用 `venv/bin/python -m pip install -r playground/legacy/requirements.txt` 安装。运行归档测试使用 `venv/bin/python -m unittest discover -s playground/legacy/tests`。

当前的[训练复访 R² 评估](../../src/metrics/predictability/)使用 `from src.metrics import assess_revisit_ceiling`。对应的[Lean 工程](../../notes/261130复访可预测性指标的Lean证明/)可在其目录内运行 `lake build`。
