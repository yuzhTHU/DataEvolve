"""在训练段搜索可预测的一步增量，再用留出时段的 PySR 测试 R² 核对复访上界。"""

import argparse
import json
import logging
import math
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
    count = int(value)
    if count < 1:
        raise argparse.ArgumentTypeError("请输入正整数或 all")
    return count


def get_parser():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    parser.add_argument("--data-dir", "--data_dir", type=Path, default=ROOT / "data/processed", help="含 data.npy 及可选 node_info.csv、time_info.csv 的目录")
    parser.add_argument("--sampling-rate", type=float, help="输入记录采样率（Hz），可覆盖数据集的默认值")
    parser.add_argument("--data-description", help="提供给搜索模型的记录说明")
    parser.add_argument("--start-frame", type=int, default=0, help="首帧的零基索引")
    parser.add_argument("--frames", type=count_or_all, default=16384, help="最多取多少连续帧，all 表示取至末尾")
    parser.add_argument("--nodes", type=count_or_all, default=4, help="最多抽取多少节点，all 表示全部")
    parser.add_argument("--seed", type=int, default=0, help="输入节点抽样的随机种子")
    parser.add_argument("--api", default="InternAPI", help="已注册的 API 类名")
    parser.add_argument("--model", default="intern-s2", help="候选生成模型")
    parser.add_argument("--thinking-mode", action="store_true", help="开启 Intern 模型的思考模式")
    parser.add_argument("--rounds", type=int, default=50, help="模型提议候选的轮数，0 表示只比较起点")
    parser.add_argument("--candidates-per-round", type=int, default=3, help="每轮候选数")
    parser.add_argument("--top-k", type=int, default=3, help="反馈给模型的高分方案数")
    parser.add_argument("--start", help='起点步骤的 JSON 文本或 .json 文件；复访搜索默认先比较预设起点')
    parser.add_argument("--start-callable", metavar="MODULE:FUNCTION", help="用指定 Python 函数作为起点，或重放 JSON 中的起点函数")
    operation_names = sorted(OPERATIONS)
    parser.add_argument("--operations", nargs="+", choices=operation_names, metavar="OP",
                        help="允许模型组合的操作；复访搜索默认使用能在测试段按相同定义重放的因果操作")
    parser.add_argument("--evaluator", choices=["RevisitCeilingEvaluator", "KaplanGlassEvaluator", "WeightedEvaluator", "LLMEvaluator"],
                        default="RevisitCeilingEvaluator", help="复访搜索按训练段内跨块预测 R² 排序，同时估计可预测 R² 上界")
    parser.add_argument("--revisit-block", type=int, default=256, help="复访块长，同时用作训练和测试之间的隔离帧数")
    parser.add_argument("--pysr", action=argparse.BooleanOptionalAction, default=None,
                        help="对最佳方案运行一次 PySR 留出测试，复访搜索默认开启")
    parser.add_argument("--pysr-seconds", type=int, default=30, help="每个输出坐标的 PySR 搜索预算（秒，另计初始化）")
    parser.add_argument("--pysr-options", type=json.loads, help="PySR 参数 JSON 对象，可覆盖运算符、表达式大小、迭代数等")
    parser.add_argument("--pysr-python", help="已安装 PySR 的 Python 解释器路径")
    parser.add_argument("--operation-timeout", type=timeout_seconds, default=DEFAULT_OPERATION_TIMEOUT,
                        help="每个预处理步骤独立的时限（秒），超时后继续评估下一个候选")
    parser.add_argument("--metric-timeout", type=timeout_seconds, default=DEFAULT_METRIC_TIMEOUT,
                        help="每个指标在每个连续片段的独立时限（秒），也用于最佳方案报告与模型评审")
    parser.add_argument("--bins", type=int, default=4, help="Kaplan–Glass 每个维度的分箱数")
    parser.add_argument("--weights", type=json.loads, help='WeightedEvaluator 的权重，如 {"kaplan_glass":1,"spectral_entropy":0.2}，也可使用 wayland、increment_r2 或 state_increment_r2')
    parser.add_argument("--diagnostic-frames", type=count_or_all, default=2048, help="补充指标取输出的前多少帧，all 表示全部")
    parser.add_argument("--diagnostic-variables", type=count_or_all, default=16, help="补充指标取输出的前多少列，all 表示全部")
    parser.add_argument("--review-weight", type=float, help="LLMEvaluator 的模型评分权重，默认为 0（只记录评语）")
    levels = ("DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL")
    parser.add_argument("--console-log-level", "--log-level", type=str.upper, default="INFO", choices=levels,
                        help="终端日志级别，DEBUG 显示操作和指标细节")
    parser.add_argument("--file-log-level", type=str.upper, default="DEBUG", choices=levels,
                        help="run.log 的日志级别")
    parser.add_argument("--progress-interval", type=progress_interval, default=DEFAULT_PROGRESS_INTERVAL,
                        metavar="秒", help="进度报告间隔（秒），支持小数，设为 0 关闭定时报告")
    parser.add_argument("--output-root", type=Path, default=ROOT / "results/scripts" / Path(__file__).stem,
                        help="每次运行在此目录下新建独立子目录")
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
        return RevisitCeilingEvaluator(data, block=args.revisit_block, metric_timeout=args.metric_timeout)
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


def main(args):
    run_dir = args.output_root.resolve() / datetime.now().strftime("%y%m%d-%H%M%S-%f-search")
    run_dir.mkdir(parents=True)
    configure_logging(run_dir / "run.log", level=args.console_log_level, file_level=args.file_log_level, force=True)
    for name in ("httpx", "httpcore", "openai"):
        logging.getLogger(name).setLevel(logging.WARNING)
    logging.info("开始搜索  |  %d 轮 × 每轮 %d 个候选  |  评分器 %s\n    模型  %s\n    输出  %s",
                 args.rounds, args.candidates_per_round, args.evaluator, args.model, run_dir)
    with report_progress("加载输入数据", interval=args.progress_interval) as progress:
        return run_search(args, run_dir, progress)


def log_conclusion(pipeline, report):
    chain = f"x_0 → {pipeline} → x" if pipeline else "x_0 → x（原样输入）"
    estimate = report["state_increment_r2"]
    if estimate is None:
        reason = report["errors"]["state_increment_r2"]
        conclusion = f"邻域增量方差指标 state_increment_r2 未能估计最佳 R²（{reason}）"
    else:
        interval = estimate["ci95"]
        ci = (f"，近似 95% 区间 [{interval[0]:.3f}, {interval[1]:.3f}]（固定近邻库）"
              if interval is not None else "，95% 区间不可估")
        conclusion = (f"根据邻域增量方差指标 state_increment_r2，{estimate['lag_frames']} 帧增量 "
                      f"Δx = f(x) 的最佳 R² 估计约为 {estimate['r2']:.3f}（{estimate['level']}）{ci}。")
    logging.info("最佳数据处理操作为 %s\n    %s", chain, conclusion)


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
    from src.search.revisit_report import describe_revisit_result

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
                block=args.revisit_block, run_lengths=[s.stop - s.start - 1 for s in test.segments])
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
    elif args.pysr:
        logging.error("PySR 对照未完成  |  %s  |  %s", result["status"], result.get("reason", ""))
    summary = describe_revisit_result(winner.details, result, steps=winner.steps,
                                      original=report["original_training"], candidates=history)
    report["summary"] = summary
    write_json(path, report)
    (run_dir / "summary.txt").write_text(summary + "\n", encoding="utf-8")
    logging.info("\n%s\n    %s", summary, run_dir / "summary.txt")
    return result["status"] in ("ok", "disabled")


def run_search(args, run_dir, progress):
    revisit = args.evaluator == "RevisitCeilingEvaluator"
    if args.pysr is None:
        args.pysr = revisit
    if args.operations is None:
        args.operations = list(REVISIT_OPERATIONS) if revisit else sorted(OPERATIONS)
    config = dict(vars(args))
    search = None
    status = "completed"
    try:
        write_json(run_dir / "config.json", config)
        if args.pysr and not revisit:
            raise ValueError("--pysr 需要与复访评分器一起使用，以保证搜索和上界评估使用相同的训练段")
        if args.pysr and (args.pysr_seconds < 1 or
                          (args.pysr_options is not None and not isinstance(args.pysr_options, dict))):
            raise ValueError("--pysr-seconds 需为正整数，--pysr-options 需为 JSON 对象")
        data, config["input"] = load_segment(args)
        operations = {name: OPERATIONS[name] for name in args.operations}
        start, config["start_steps"] = load_start(args.start, args.start_callable, operations, args.operation_timeout)
        start_frame, stop_frame = config["input"]["frames"]
        frame_count, node_count = data.shape
        logging.info(f"输入就绪  |  {frame_count:,} 帧 × {node_count:,} 节点  |  原始帧 [{start_frame:,}, {stop_frame:,})")
        initial_candidates = []
        if revisit:
            data, test_data = chronological_holdout(data, train_fraction=.75, gap=args.revisit_block)
            train_stop = start_frame + data.time_num
            test_start = stop_frame - test_data.time_num
            config["split"] = {"train_frames": [start_frame, train_stop], "gap_frames": [train_stop, test_start],
                               "test_frames": [test_start, stop_frame], "intervals": "half-open"}
            logging.info("按原始帧先切分  |  训练 [%d,%d)  |  隔离 %d 帧  |  留出测试 [%d,%d)",
                         start_frame, train_stop, test_start - train_stop, test_start, stop_frame)
            if start is None:
                initial_candidates = revisit_initial_candidates(node_count, operations)
        config["initial_candidates"] = initial_candidates
        write_json(run_dir / "config.json", config)
        progress("初始化评分器与搜索器")
        client_class = load_api(args.api)
        api = None
        if args.rounds > 0 or args.evaluator == "LLMEvaluator":
            api = client_class(model=args.model, thinking_mode=args.thinking_mode)
        evaluator = make_evaluator(args, data, api)
        search = DataProcessorEvolver(data, api, evaluator, operations=operations, operation_timeout=args.operation_timeout,
                                      bins=args.bins, diagnostic_frames=args.diagnostic_frames,
                                      diagnostic_variables=args.diagnostic_variables)
        logging.info("开始评估搜索起点")
        search.evolve(start=start, rounds=args.rounds, candidates_per_round=args.candidates_per_round,
                      top_k=args.top_k, progress=progress, initial_candidates=initial_candidates)
    except KeyboardInterrupt:
        status = "interrupted"
        logging.warning("搜索已中断，保存已评估的候选")
    except Exception:
        status = "failed"
        logging.exception("搜索失败")
    finally:
        progress("保存候选与搜索结果")
        history = []
        winner = best = None
        if search is not None:
            marker = [{"op": start_name(search.operations)}]
            for trial in search.history:
                steps = trial.steps
                # Expand a replayed callable prefix so best.json can be used again with the original function.
                if args.start_callable and config["start_steps"] is not None and steps[:1] == marker:
                    steps = config["start_steps"] + steps[1:]
                record = {"round": trial.round, "steps": steps, "score": trial.score, "details": trial.details,
                          "metrics": {k: v if math.isfinite(v) else None for k, v in trial.metrics.items()}}
                history.append(record)
                if winner is None or trial.score > winner.score:
                    winner, best = trial, record
        failures = search.failures if search is not None else []
        write_json(run_dir / "result.json", {"status": status, "best": best, "history": history, "failures": failures})
        if best is not None:
            write_json(run_dir / "best.json", best["steps"])
            pipeline = " → ".join(step["op"] for step in best["steps"]) or "原样输入"
            if revisit:
                logging.info("训练段选出的方案为 %s（第 %d 轮）。已锁定步骤和上界。", pipeline, best["round"])
            else:
                logging.info("最佳方案  |  得分 %.6g  |  第 %d 轮\n    流程  %s\n    参数  best.json",
                             best["score"], best["round"], pipeline)
                search.log_metric_comparison(winner)
        logging.info("搜索结果已保存  |  %s  |  有效方案 %d 个  |  问题记录 %d 条",
                     {"completed": "搜索完成", "interrupted": "已中断", "failed": "搜索失败"}[status], len(history), len(failures))
    if winner is not None and status != "interrupted":
        try:
            if revisit:
                success = report_revisit_winner(args, run_dir, progress, winner, search, test_data, history)
                return 0 if success and status == "completed" else 1
            logging.info("正在重放最佳方案，计算 best_metrics.json")
            progress("重放最佳方案")
            output = search.evaluator.process(winner.processor, validate=False)
            api_error = None
            if api is None:
                try:
                    api = client_class(model=args.model, thinking_mode=args.thinking_mode)
                except Exception as exc:
                    api_error = str(exc)
            processor = best["steps"]
            if args.start_callable and winner.steps[:1] == marker:
                processor = {"steps": processor, "start_callable": args.start_callable}
            progress("生成最佳方案指标与模型评审")
            report = metric_report(output, bins=args.bins, frames=args.diagnostic_frames,
                                   variables=args.diagnostic_variables, processor=processor, evaluation=winner.details, api=api,
                                   metric_timeout=args.metric_timeout, include_state_r2=True)
            if api_error is not None:
                report["errors"]["llm_review"] = api_error
            write_json(run_dir / "best_metrics.json", report)
            segments = report.get("segments", [report])
            errors = len(report["errors"])
            if "segments" in report:
                errors += sum(len(segment["errors"]) for segment in segments)
            logging.info("指标报告已保存  |  %d 个片段  |  %d 条诊断问题  |  best_metrics.json", len(segments), errors)
            review = report["llm_review"]
            if review is None:
                logging.warning(f"最佳方案模型评审失败：{report['errors']['llm_review']}")
            else:
                logging.info(f"最佳方案模型评审 {review['score']:.8g}，理由：{review['reason']}")
            log_conclusion(" → ".join(step["op"] for step in best["steps"]), report)
        except KeyboardInterrupt:
            logging.warning("指标报告已中断，搜索结果已保存")
            return 130
        except Exception:
            logging.exception("最佳方案的指标报告生成失败，搜索结果已保存")
            return 1
    return {"completed": 0, "interrupted": 130, "failed": 1}[status]


if __name__ == "__main__":
    sys.exit(main(get_parser().parse_args()))
