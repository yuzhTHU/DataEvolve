"""在训练段搜索可预测的一步增量，再用留出时段的 PySR 测试 R² 核对复访上界。"""

import argparse
import json
import logging
import math
import os
import sys
from datetime import datetime
from importlib import import_module
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.api import load_api
from src.core import load_brain_neuron_data
from src.evaluator import (KaplanGlassEvaluator, LLMEvaluator, RevisitCeilingEvaluator,
                           WeightedEvaluator, chronological_holdout, one_step_pairs)
from src.metrics.runtime import DEFAULT_METRIC_TIMEOUT, timeout_seconds
from src.operations import DEFAULT_OPERATION_TIMEOUT, OPERATIONS, sample_node_indices
from src.search import DataProcessorEvolver, build_processor
from src.search.report import metric_report, scoring_metrics
from src.search.pipeline import start_name
from src.search.revisit_report import describe_pipeline, describe_revisit_result, polynomial_comparison
from src.search.revisit_starts import revisit_initial_candidates
from src.utils import write_json
from src.utils.log_format import configure_logging
from src.utils.progress import DEFAULT_PROGRESS_INTERVAL, progress_interval, report_progress


# These operations define the same coordinates on a new recording and use only
# current/past activity. In particular, a temporal filter starts afresh on each run.
REVISIT_OPERATIONS = ("node_mean", "sample_nodes", "group_mean", "spatial_bins", "causal_narrowband")


def count_or_all(value):
    if value.lower() == "all":
        return None
    try:
        count = int(value)
    except ValueError:
        count = 0
    if count < 1:
        raise argparse.ArgumentTypeError("请输入正整数或 all")
    return count


def json_object(value):
    try:
        result = json.loads(value)
    except json.JSONDecodeError as exc:
        raise argparse.ArgumentTypeError(f"JSON 第 {exc.lineno} 行第 {exc.colno} 列有误：{exc.msg}") from exc
    if not isinstance(result, dict):
        raise argparse.ArgumentTypeError("请输入 JSON 对象")
    return result


class SearchArgumentParser(argparse.ArgumentParser):
    def parse_args(self, args=None, namespace=None):
        options = super().parse_args(args, namespace)
        limits = {"rounds": 0, "seed": 0, "start_frame": 0, "candidates_per_round": 1, "top_k": 1,
                  "revisit_block": 1, "pysr_seconds": 1, "bins": 2}
        for name, minimum in limits.items():
            if getattr(options, name) < minimum:
                self.error(f"--{name.replace('_', '-')} 至少为 {minimum}")
        if options.sampling_rate is not None and not (math.isfinite(options.sampling_rate) and options.sampling_rate > 0):
            self.error("--sampling-rate 需要大于 0 的有限数值")
        if options.pysr and options.evaluator != "RevisitCeilingEvaluator":
            self.error("--pysr 需要搭配 --evaluator RevisitCeilingEvaluator")
        if options.weights is not None and options.evaluator != "WeightedEvaluator":
            self.error("--weights 需要搭配 --evaluator WeightedEvaluator")
        if options.review_weight is not None:
            if options.evaluator != "LLMEvaluator":
                self.error("--review-weight 需要搭配 --evaluator LLMEvaluator")
            if not 0 <= options.review_weight <= 1:
                self.error("--review-weight 的取值范围为 0 至 1")
        if options.supervised_pairs is not None and options.pysr is False:
            self.error("--supervised-pairs 需要启用符号回归")
        if options.supervised_link != "identity" and options.supervised_pairs is None:
            self.error("--supervised-link 需要搭配 --supervised-pairs")
        return options


def get_parser():
    parser = SearchArgumentParser(
        prog=os.environ.get("DATAEVOLVE_SEARCH_PROG"), usage="%(prog)s [选项]",
        description=__doc__, add_help=False,
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""示例
  scripts/261128搜索.sh                            # 推荐配置，Intern-S2 提案并用 PySR 验证
  scripts/261128搜索.sh --rounds 3                 # 缩短模型搜索，保留留出验证
  scripts/261128搜索.sh --rounds 0 --no-pysr       # 本地比较预设起点，只评训练段

Intern-S2 从环境变量或项目根目录的 .env 读取 INTERN_API_KEY。""")
    common = parser.add_argument_group("常用选项")
    common.add_argument("-h", "--help", action="help", help="显示帮助并退出")
    common.add_argument("--data-dir", "--data_dir", type=Path, default=ROOT / "data/processed", metavar="目录",
                        help="含 data.npy 及可选元数据 CSV 的输入目录（默认项目内 data/processed）")
    common.add_argument("--frames", type=count_or_all, default=None, metavar="N|all",
                        help="从首帧起最多取多少连续帧（默认 all，取至末尾）")
    common.add_argument("--nodes", type=count_or_all, default=512, metavar="N|all",
                        help="最多抽取多少节点（默认 %(default)s；all 取全部）")
    common.add_argument("--rounds", type=int, default=50, metavar="N",
                        help="模型提案轮数（默认 %(default)s）；0 只比较起点，数值评分器也跳过模型评语")
    common.add_argument("--candidates-per-round", type=int, default=3, metavar="N",
                        help="每轮模型提议的候选数（默认 %(default)s）")
    common.add_argument("--pysr", action=argparse.BooleanOptionalAction, default=None,
                        help="用 PySR 在留出段验证最佳方案；复访评分默认开启，--no-pysr 跳过留出验证")
    common.add_argument("--output-root", type=Path, default=ROOT / "results/scripts" / Path(__file__).stem, metavar="目录",
                        help="每次运行在此新建子目录（默认项目内 results/scripts/261128搜索）")

    common.add_argument("--supervised-pairs", type=Path, metavar="NPZ",
                        help="对已划分的 x_train, y_train, x_test, y_test 直接做 PySR，保留指定响应")
    common.add_argument("--supervised-link", choices=("identity", "logit"), default="identity",
                        help="logit 对二元目标使用交叉熵，输出事件概率")

    setup = parser.add_argument_group("数据与搜索设置")
    setup.add_argument("--start-frame", type=int, default=0, metavar="N", help="首帧的零基索引（默认 %(default)s）")
    setup.add_argument("--seed", type=int, default=0, metavar="N", help="节点抽样和验证的随机种子（默认 %(default)s）")
    setup.add_argument("--sampling-rate", type=float, metavar="HZ", help="覆盖输入记录的采样率")
    setup.add_argument("--data-description", metavar="文本", help="提供给搜索模型的记录说明")
    setup.add_argument("--api", default="InternAPI", help="API 类名（默认 %(default)s）")
    setup.add_argument("--model", default="intern-s2", help="候选生成模型（默认 %(default)s）")
    setup.add_argument("--thinking-mode", action="store_true", help="开启 Intern 模型的思考模式（默认关闭）")
    setup.add_argument("--top-k", type=int, default=3, metavar="N", help="反馈给模型的高分方案数（默认 %(default)s）")
    setup.add_argument("--start", metavar="JSON|文件", help="从 JSON 步骤或 best.json 开始；复访搜索默认比较预设起点")
    setup.add_argument("--start-callable", metavar="MODULE:FUNCTION", help="用 Python 函数作为起点，或重放 JSON 中的起点函数")
    setup.add_argument("--operations", nargs="+", choices=sorted(OPERATIONS), metavar="OP",
                       help="允许搜索的操作；复访默认使用可在测试段原样重放的因果操作，其余评分器默认使用全部操作")

    scoring = parser.add_argument_group("评分与留出验证")
    scoring.add_argument("--evaluator", choices=["RevisitCeilingEvaluator", "KaplanGlassEvaluator", "WeightedEvaluator", "LLMEvaluator"],
                         default="RevisitCeilingEvaluator", help="默认 %(default)s，按训练段内跨时段预测 R² 排名")
    scoring.add_argument("--revisit-block", type=int, default=256, metavar="N", help="复访块长及训练和留出段间隔（默认 %(default)s 帧）")
    scoring.add_argument("--formula-degree", type=int, choices=(1, 2, 3), default=3,
                         help="快速下界使用的最高多项式次数（1 为仿射，默认 %(default)s），不限制 PySR")
    scoring.add_argument("--pysr-seconds", type=int, default=30, metavar="秒",
                         help="每个输出坐标的 PySR 搜索预算（默认 %(default)s 秒，另计 Julia 初始化）")
    scoring.add_argument("--pysr-options", type=json_object, metavar="JSON", help='PySR 参数，例如 \'{"maxsize":40,"niterations":200}\'')
    scoring.add_argument("--pysr-python", metavar="路径", help="指定已装 PySR 的 Python，默认自动查找")
    scoring.add_argument("--bins", type=int, default=4, metavar="N", help="Kaplan–Glass 各维分箱数（默认 %(default)s）")
    scoring.add_argument("--weights", type=json_object, metavar="JSON",
                         help='WeightedEvaluator 指标权重（默认 \'{"kaplan_glass":1}\'）')
    scoring.add_argument("--diagnostic-frames", type=count_or_all, default=2048, metavar="N|all",
                         help="补充指标使用的前若干帧（默认 %(default)s）")
    scoring.add_argument("--diagnostic-variables", type=count_or_all, default=16, metavar="N|all",
                         help="补充指标使用的前若干列（默认 %(default)s）")
    scoring.add_argument("--review-weight", type=float, metavar="权重", help="LLMEvaluator 的模型评分权重（默认 0，只记录评语）")

    runtime = parser.add_argument_group("日志与运行时限")
    levels = ("DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL")
    runtime.add_argument("--console-log-level", "--log-level", type=str.upper, default="INFO", choices=levels,
                         help="终端日志级别（默认 %(default)s，DEBUG 展开诊断）")
    runtime.add_argument("--file-log-level", type=str.upper, default="DEBUG", choices=levels,
                         help="run.log 的日志级别（默认 %(default)s）")
    runtime.add_argument("--progress-interval", type=progress_interval, default=DEFAULT_PROGRESS_INTERVAL, metavar="秒",
                         help="长步骤进度提示间隔（默认 %(default)s 秒，0 关闭定时提示）")
    runtime.add_argument("--operation-timeout", type=timeout_seconds, default=DEFAULT_OPERATION_TIMEOUT, metavar="秒",
                         help="每个预处理步骤的时限（默认 %(default)g 秒）")
    runtime.add_argument("--metric-timeout", type=timeout_seconds, default=DEFAULT_METRIC_TIMEOUT, metavar="秒",
                         help="每段、每个指标的时限，也用于最佳方案报告与模型评审（默认 %(default)g 秒）")
    return parser


def load_segment(args):
    directory = args.data_dir.resolve()
    recording = load_brain_neuron_data(directory, sampling_rate=args.sampling_rate, data_description=args.data_description)
    if not 0 <= args.start_frame < recording.time_num:
        raise ValueError("start-frame 应在记录范围内")
    stop = recording.time_num if args.frames is None else min(args.start_frame + args.frames, recording.time_num)
    segment = recording.select_frames(slice(args.start_frame, stop))
    indices = None
    if args.nodes is not None and args.nodes < recording.node_num:
        indices = sample_node_indices(recording.node_num, args.nodes, seed=args.seed)
        segment = segment.select_nodes(indices)
    selection = {"file": str(directory / "data.npy"), "source_shape": list(recording.shape),
                 "shape": list(segment.shape), "frames": [args.start_frame, stop],
                 "node_indices": "all" if indices is None else indices.tolist(), **segment.summary()}
    return segment, selection


def make_evaluator(args, data, api):
    if args.weights is not None and args.evaluator != "WeightedEvaluator":
        raise ValueError("--weights 需要与 --evaluator WeightedEvaluator 一起使用")
    if args.review_weight is not None and args.evaluator != "LLMEvaluator":
        raise ValueError("--review-weight 需要与 --evaluator LLMEvaluator 一起使用")
    if args.evaluator == "RevisitCeilingEvaluator":
        return RevisitCeilingEvaluator(data, block=args.revisit_block, metric_timeout=args.metric_timeout,
                                      formula_degree=args.formula_degree)
    if args.evaluator == "WeightedEvaluator":
        metrics = scoring_metrics(args.bins)
        weights = {"kaplan_glass": 1.0} if args.weights is None else args.weights
        if not isinstance(weights, dict) or not weights or weights.keys() - metrics.keys():
            raise ValueError(f"--weights 应包含以下指标及其权重：{', '.join(metrics)}")
        return WeightedEvaluator(data, {key: metrics[key] for key in weights}, weights=weights, metric_timeout=args.metric_timeout)
    evaluator = KaplanGlassEvaluator(data, bins=args.bins, metric_timeout=args.metric_timeout)
    if args.evaluator == "LLMEvaluator":
        return LLMEvaluator(evaluator, api, weight=args.review_weight or 0.0)
    return evaluator


def load_start(spec, callable_path, operations, operation_timeout=DEFAULT_OPERATION_TIMEOUT):
    steps = None
    if spec is not None:
        text = Path(spec).read_text(encoding="utf-8") if spec.lower().endswith(".json") else spec
        steps = json.loads(text)
        if not isinstance(steps, list):
            raise ValueError("--start 应为 JSON 步骤列表")
    if not callable_path:
        return steps, steps
    module, sep, name = callable_path.partition(":")
    if not sep or not module or not name:
        raise ValueError("--start-callable 的格式为 module:function")
    function = getattr(import_module(module), name)
    if not callable(function):
        raise ValueError(f"{callable_path} 不是可调用的函数")
    start = function if steps is None else build_processor(steps, operations, start=function, operation_timeout=operation_timeout)
    return start, steps


def run_supervised_pairs(args, run_dir, progress):
    """Fit an explicit response on a caller-frozen train/test split."""
    from src.search.pysr_validation import run_pysr_validation

    path = args.supervised_pairs.resolve()
    write_json(run_dir / "config.json", {"supervised_pairs": str(path), "pysr_seconds": args.pysr_seconds,
                                        "pysr_options": args.pysr_options, "seed": args.seed,
                                        "link": args.supervised_link})
    try:
        with np.load(path, allow_pickle=False) as data:
            train_x, train_y = data["x_train"], data["y_train"]
            test_x, test_y = data["x_test"], data["y_test"]
            lengths = data["test_run_lengths"] if "test_run_lengths" in data else None
        progress("用 PySR 搜索指定响应的预测式")
        logging.info("指定响应符号回归 · 训练 %s 行，留出 %s 行", len(train_x), len(test_x))
        result = run_pysr_validation(
            train_x, train_y, test_x, test_y, output_dir=run_dir / "pysr",
            seconds=args.pysr_seconds, options=args.pysr_options, seed=args.seed,
            python=args.pysr_python, block=args.revisit_block, formula_degree=args.formula_degree,
            run_lengths=lengths, link=args.supervised_link)
    except (OSError, KeyError, TypeError, ValueError) as exc:
        result = {"status": "failed", "reason": f"{type(exc).__name__}: {exc}"}
    write_json(run_dir / "best_metrics.json", result)
    if result["status"] != "ok":
        logging.error("指定响应的符号回归失败 · %s", result.get("reason"))
        return 1
    logging.info("留出 R² %.5g · %s", result["test_r2"], run_dir / "best_metrics.json")
    return 0


def main(args):
    run_dir = args.output_root.resolve() / datetime.now().strftime("%y%m%d-%H%M%S-%f-search")
    try:
        run_dir.mkdir(parents=True)
        configure_logging(run_dir / "run.log", level=args.console_log_level, file_level=args.file_log_level,
                          compact_console=True, force=True)
    except OSError as exc:
        print(f"无法创建运行目录或日志 {run_dir}（{exc}）", file=sys.stderr)
        return 1
    for name in ("httpx", "httpcore", "openai"):
        logging.getLogger(name).setLevel(logging.WARNING)

    try:
        with report_progress("加载输入数据", interval=args.progress_interval) as progress:
            if args.supervised_pairs is not None:
                return run_supervised_pairs(args, run_dir, progress)
            return run_search(args, run_dir, progress)
    except OSError:
        logging.exception("无法写入运行结果 · %s", run_dir)
        return 1


def log_metric_conclusion(report):
    estimate = report["state_increment_r2"]
    if estimate is not None:
        interval = estimate["ci95"]
        ci = f"，近似 95% 区间 [{interval[0]:.3f}, {interval[1]:.3f}]（固定近邻库）" if interval else ""
        logging.info("邻域增量方差估计 · %d 帧增量的可预测 R² %.3f%s", estimate["lag_frames"], estimate["r2"], ci)
    else:
        logging.warning("邻域增量方差估计不可用 · %s", report["errors"]["state_increment_r2"])


def shuffled_test_pairs(recording, processor, *, seed, state_columns, count=8):
    """Shuffle whole frames inside continuous runs of the same annotated state."""
    cuts = {0, recording.time_num, *recording.breaks}
    for col in state_columns:
        labels = recording.time_info[col].astype("category").cat.codes.to_numpy()
        cuts.update(np.flatnonzero(labels[1:] != labels[:-1]) + 1)
    cuts = sorted(cuts)
    runs = [slice(a, b) for a, b in zip(cuts, cuts[1:]) if b - a > 1]
    if not runs:
        raise ValueError("每个连续状态段均只有一帧，无法打乱时序")
    rng = np.random.default_rng(seed)
    for _ in range(count):
        order = np.arange(recording.time_num)
        for run in runs:
            rng.shuffle(order[run])
        replay = processor(recording.with_data(recording.data[order]))
        yield one_step_pairs(replay)


def report_revisit_winner(args, run_dir, progress, winner, search, test_data, history):
    from src.search.pysr_validation import run_pysr_validation

    ceiling = winner.details["ceiling"]
    report = {"target": "z[t+1] - z[t] from z[t]", "steps": winner.steps,
              "training": winner.details, "original_training": search.original.details if search.original else None,
              "pysr": {"status": "pending" if args.pysr else "disabled"}}
    path = run_dir / "best_metrics.json"
    write_json(path, report)  # Freeze the winning audit before opening the test segment.

    # Refitting PCA, clustering or standardization on a new recording changes
    # the target coordinates. A centered smoother also observes future frames.
    replayable = {*REVISIT_OPERATIONS, "state_slices"}
    unsupported = [s["op"] for s in winner.steps if s["op"] not in replayable
                   or (s["op"] == "sample_nodes" and s.get("seed", 0) is None)]
    if args.pysr and unsupported:
        reason = f"测试段没有已验证的同坐标因果重放实现：{', '.join(unsupported)}"
        report["pysr"] = {"status": "unsupported_preprocessing", "reason": reason}
    elif args.pysr:
        try:
            progress("在最佳方案上训练 PySR 并核对留出测试段")
            logging.info("开始 PySR 留出验证 · %d 个输出坐标，每个最多 %d 秒，另计 Julia 初始化",
                         winner.details["shape"][1], args.pysr_seconds)
            train = search.evaluator.process(winner.processor, validate=False)
            test = winner.processor(test_data)
            if not train.node_info.equals(test.node_info):
                raise ValueError("训练段和测试段的输出坐标不同")
            x_train, y_train = one_step_pairs(train)
            x_test, y_test = one_step_pairs(test)
            controls = ()
            state_columns = set()
            filtered = any(step["op"] == "causal_narrowband" for step in winner.steps)
            if filtered:
                state_columns.update(step.get("column", "stimuli") for step in winner.steps
                                     if step["op"] == "state_slices")
                if "stimuli" in test_data.time_info:
                    state_columns.add("stimuli")
                controls = shuffled_test_pairs(test_data, winner.processor, seed=args.seed, state_columns=state_columns)
            report["pysr"] = run_pysr_validation(
                x_train, y_train, x_test, y_test, output_dir=run_dir / "pysr", seconds=args.pysr_seconds,
                options=args.pysr_options, python=args.pysr_python, seed=args.seed, controls=controls,
                block=args.revisit_block, formula_degree=args.formula_degree,
                run_lengths=[s.stop - s.start - 1 for s in test.segments])
            if filtered and "time_shuffle_control" in report["pysr"]:
                report["pysr"]["time_shuffle_control"].update(seed=args.seed, within_state_columns=sorted(state_columns))
        except KeyboardInterrupt:
            report["pysr"] = {"status": "interrupted"}
            write_json(path, report)
            raise
        except Exception as exc:
            report["pysr"] = {"status": "failed", "reason": f"{type(exc).__name__}: {exc}"}
    result = report["pysr"]
    if result["status"] == "ok":
        measured = result["test_r2"]
        report["comparison"] = {"status": ceiling["status"], "pysr_test_r2": measured,
                                "screened_upper_minus_test_r2": ceiling["screened_upper"] - measured,
                                "conservative_upper_minus_test_r2": ceiling["conservative_upper"] - measured}
    summary = describe_revisit_result(winner.details, result, steps=winner.steps,
                                      original=report["original_training"], candidates=history)
    report["summary"] = summary
    write_json(path, report)
    (run_dir / "summary.txt").write_text(summary + "\n", encoding="utf-8")
    if result["status"] == "ok":
        baselines = result.get("baselines", {})
        scores = [f"PySR {result['test_r2']:.5g}"]
        for key, label in (("affine_r2", "线性公式"), ("train_mean_r2", "训练均值")):
            if key in baselines:
                scores.append(f"{label} {baselines[key]:.5g}")
        logging.info("留出测试 R² · %s", "，".join(scores))
        if any(step["op"] == "causal_narrowband" for step in winner.steps):
            control = result.get("time_shuffle_control", {})
            if control.get("status") == "ok":
                logging.info("打乱原始时序再滤波 · %d 次对照 R² 范围 [%.4f, %.4f]",
                             control["n"], control["min_r2"], control["max_r2"])
            else:
                logging.warning("缺少时序打乱对照，无法区分滤波器自身的贡献")
    elif args.pysr:
        logging.error("PySR 留出验证未完成 · %s", result.get("reason") or result["status"])
    comparison = polynomial_comparison(result.get("formula_floor"))
    if comparison:
        logging.info("%s", comparison)
    logging.debug("%s", summary)
    return result["status"] in ("ok", "disabled")


def save_candidates(run_dir, search, config, status):
    history = []
    winner = best = None
    if search is not None:
        marker = [{"op": start_name(search.operations)}]
        for trial in search.history:
            steps = trial.steps
            # Expand a replayed callable prefix so best.json can be used again with the original function.
            if config["start_callable"] and config["start_steps"] is not None and steps[:1] == marker:
                steps = config["start_steps"] + steps[1:]
            record = {"round": trial.round, "steps": steps, "score": trial.score, "details": trial.details,
                      "metrics": {k: v if math.isfinite(v) else None for k, v in trial.metrics.items()}}
            history.append(record)
            if winner is None or trial.score > winner.score:
                winner, best = trial, record
    failures = search.failures if search is not None else []
    result = {"status": status, "best": best, "history": history, "failures": failures}
    result_path = run_dir / "result.json"
    write_json(result_path, result)
    if best is not None:
        write_json(run_dir / "best.json", best["steps"])
    return result, winner


def report_metric_winner(args, run_dir, progress, winner, steps, search, api):
    search.log_metric_comparison(winner)
    progress("重放最佳方案，生成指标报告")
    output = search.evaluator.process(winner.processor, validate=False)
    processor = steps
    if args.start_callable and winner.steps[:1] == [{"op": start_name(search.operations)}]:
        processor = {"steps": processor, "start_callable": args.start_callable}
    report = metric_report(output, bins=args.bins, frames=args.diagnostic_frames,
                           variables=args.diagnostic_variables, processor=processor, evaluation=winner.details,
                           api=api, metric_timeout=args.metric_timeout, include_state_r2=True,
                           include_review=api is not None)
    write_json(run_dir / "best_metrics.json", report)
    errors = len(report["errors"]) + sum(len(s["errors"]) for s in report.get("segments", []))
    if errors:
        logging.warning("有 %d 项诊断未完成，原因已写入 best_metrics.json", errors)
    if report.get("llm_review"):
        logging.debug("最佳方案模型评审 · %s", report.get("llm_review"))
    log_metric_conclusion(report)


def run_search(args, run_dir, progress):
    revisit = args.evaluator == "RevisitCeilingEvaluator"
    if args.pysr is None:
        args.pysr = revisit
    if args.operations is None:
        args.operations = list(REVISIT_OPERATIONS) if revisit else sorted(OPERATIONS)
    config = dict(vars(args))
    plan = f"{args.model} 提案 {args.rounds} 轮 × {args.candidates_per_round} 个" if args.rounds else "只比较起点"
    if not args.rounds and args.evaluator == "LLMEvaluator":
        plan += f"（由 {args.model} 评审）"
    objective = "按训练跨块预测 R² 排序" if revisit else f"按 {args.evaluator} 评分"
    if revisit:
        objective += "，PySR 留出验证" if args.pysr else "，仅训练段"
    logging.info("%s · %s\n运行目录  %s", plan, objective, run_dir)
    search = None
    try:
        write_json(run_dir / "config.json", config)
        if args.pysr and not revisit:
            raise ValueError("--pysr 需要与复访评分器一起使用，以保证搜索和上界评估使用相同的训练段")
        if args.pysr and (args.pysr_seconds < 1 or
                          (args.pysr_options is not None and not isinstance(args.pysr_options, dict))):
            raise ValueError("--pysr-seconds 需为正整数，--pysr-options 需为 JSON 对象")
        api = None
        if args.rounds > 0 or args.evaluator == "LLMEvaluator":
            api = load_api(args.api)(model=args.model, thinking_mode=args.thinking_mode)
        data, config["input"] = load_segment(args)
        operations = {name: OPERATIONS[name] for name in args.operations}
        start, config["start_steps"] = load_start(args.start, args.start_callable, operations, args.operation_timeout)
        start_frame, stop_frame = config["input"]["frames"]
        frame_count, node_count = data.shape
        source_frames, source_nodes = config["input"]["source_shape"]
        selection = []
        if frame_count < source_frames:
            selection.append(f"原始帧 [{start_frame:,}, {stop_frame:,})")
        if node_count < source_nodes:
            selection.append(f"从 {source_nodes:,} 个节点抽样，种子 {args.seed}")
        selection = f"（{'；'.join(selection)}）" if selection else ""
        logging.info("输入 · %s 帧 × %s 节点%s", f"{frame_count:,}", f"{node_count:,}", selection)
        initial_candidates = []
        if revisit:
            data, test_data = chronological_holdout(data, train_fraction=.75, gap=args.revisit_block)
            train_stop = start_frame + data.time_num
            test_start = stop_frame - test_data.time_num
            config["split"] = {"train_frames": [start_frame, train_stop], "gap_frames": [train_stop, test_start],
                               "test_frames": [test_start, stop_frame], "intervals": "half-open"}
            logging.info("按时间切分 · 训练 %s 帧，隔离 %s 帧，留出 %s 帧",
                         f"{data.time_num:,}", f"{test_start - train_stop:,}", f"{test_data.time_num:,}")
            if start is None:
                initial_candidates = revisit_initial_candidates(node_count, operations)
        config["initial_candidates"] = initial_candidates
        write_json(run_dir / "config.json", config)
        progress("初始化评分器与搜索器")
        evaluator = make_evaluator(args, data, api)
        search = DataProcessorEvolver(data, api, evaluator, operations=operations, operation_timeout=args.operation_timeout,
                                      bins=args.bins, diagnostic_frames=args.diagnostic_frames,
                                      diagnostic_variables=args.diagnostic_variables)
        search.evolve(start=start, rounds=args.rounds, candidates_per_round=args.candidates_per_round,
                      top_k=args.top_k, progress=progress, initial_candidates=initial_candidates)
    except KeyboardInterrupt:
        status = "interrupted"
        logging.warning("搜索已中断")
    except Exception:
        status = "failed"
        logging.exception("搜索失败")
    else:
        status = "reporting"

    progress("保存候选与搜索结果")
    try:
        result, winner = save_candidates(run_dir, search, config, status)
    except KeyboardInterrupt:
        status = "interrupted"
        logging.warning("已中断，正在保存已评估的候选")
        result, winner = save_candidates(run_dir, search, config, status)
    result_path = run_dir / "result.json"
    history, failures = result["history"], result["failures"]
    if status in ("failed", "interrupted"):
        logging.log(logging.WARNING if status == "interrupted" else logging.ERROR,
                    "已保存 %d 个有效方案 · %s", len(history), result_path)
        return 130 if status == "interrupted" else 1

    best = result["best"]
    origin = "起点" if best["round"] == 0 else f"第 {best['round']} 轮"
    pipeline = describe_pipeline(best["steps"])
    try:
        if revisit:
            cap = winner.details["ceiling"]
            upper = (f"复访条件上界 {cap['conservative_upper']:.5g}"
                     if cap["status"] == "supported" else "复访未给出受支持的上界")
            logging.info("最佳方案（%s）· %s · 训练跨块预测 R² %.5g · %s", origin, pipeline, winner.score, upper)
            success = report_revisit_winner(args, run_dir, progress, winner, search, test_data, history)
            status = "completed" if success else "failed"
        else:
            logging.info("最佳方案（%s）· %s · 得分 %.6g · 正在计算指标", origin, pipeline, winner.score)
            report_metric_winner(args, run_dir, progress, winner, best["steps"], search, api)
            status = "completed"
    except KeyboardInterrupt:
        status = "interrupted"
        logging.warning("最佳方案报告已中断")
    except Exception:
        status = "failed"
        logging.exception("最佳方案报告失败")
    result["status"] = status
    try:
        write_json(result_path, result)
    except KeyboardInterrupt:
        result["status"] = status = "interrupted"
        write_json(result_path, result)
    if status != "completed":
        logging.log(logging.WARNING if status == "interrupted" else logging.ERROR, "训练结果已保存 · %s", result_path)
        return 130 if status == "interrupted" else 1
    report_path = run_dir / ("summary.txt" if revisit else "best_metrics.json")
    logging.info("完成 · %d 个有效方案，%d 条问题记录 · %s", len(history), len(failures), report_path)
    return 0


if __name__ == "__main__":
    sys.exit(main(get_parser().parse_args()))
