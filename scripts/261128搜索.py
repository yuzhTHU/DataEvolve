"""在一段连续的神经活动记录上搜索预处理方案。"""

import argparse
import json
import logging
import math
import sys
from datetime import datetime
from importlib import import_module
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.api import load_api
from src.core import load_brain_neuron_data
from src.evaluator import KaplanGlassEvaluator, LLMEvaluator, WeightedEvaluator
from src.metrics._timeout import DEFAULT_METRIC_TIMEOUT, timeout_seconds
from src.operations import DEFAULT_OPERATION_TIMEOUT, OPERATIONS, sample_node_indices
from src.search import DataProcessorEvolver, build_processor
from src.search.report import metric_report, scoring_metrics
from src.search.pipeline import start_name
from src.utils import write_json
from src.utils.log_format import configure_logging
from src.utils.progress import DEFAULT_PROGRESS_INTERVAL, progress_interval, report_progress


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
    parser.add_argument("--frames", type=count_or_all, default='all', help="最多取多少连续帧，all 表示取至末尾")
    parser.add_argument("--nodes", type=count_or_all, default='all', help="最多抽取多少节点，all 表示全部")
    parser.add_argument("--seed", type=int, default=0, help="输入节点抽样的随机种子")
    parser.add_argument("--api", default="InternAPI", help="已注册的 API 类名")
    parser.add_argument("--model", default="intern-s2", help="候选生成模型")
    parser.add_argument("--thinking-mode", action="store_true", help="开启 Intern 模型的思考模式")
    parser.add_argument("--rounds", type=int, default=5, help="生成候选的轮数，0 表示只评起点")
    parser.add_argument("--candidates-per-round", type=int, default=3, help="每轮候选数")
    parser.add_argument("--top-k", type=int, default=3, help="反馈给模型的高分方案数")
    parser.add_argument("--start", help='起点步骤的 JSON 文本或 .json 文件，默认为原样输入')
    parser.add_argument("--start-callable", metavar="MODULE:FUNCTION", help="用指定 Python 函数作为起点，或重放 JSON 中的起点函数")
    operation_names = sorted(OPERATIONS)
    parser.add_argument("--operations", nargs="+", choices=operation_names, default=operation_names,
                        metavar="OP", help="允许模型组合的操作")
    parser.add_argument("--evaluator", choices=["KaplanGlassEvaluator", "WeightedEvaluator", "LLMEvaluator"],
                        default="KaplanGlassEvaluator", help="评分器")
    parser.add_argument("--operation-timeout", type=timeout_seconds, default=DEFAULT_OPERATION_TIMEOUT,
                        help="每个预处理步骤独立的时限（秒），超时后继续评估下一个候选")
    parser.add_argument("--metric-timeout", type=timeout_seconds, default=DEFAULT_METRIC_TIMEOUT,
                        help="每个指标在每个连续片段的独立时限（秒），也用于最佳方案报告与模型评审")
    parser.add_argument("--bins", type=int, default=4, help="Kaplan–Glass 每个维度的分箱数")
    parser.add_argument("--weights", type=json.loads, help='WeightedEvaluator 的权重，如 {"kaplan_glass":1,"spectral_entropy":0.2}，也可使用 wayland、increment_r2 或 state_increment_r2')
    parser.add_argument("--diagnostic-frames", type=count_or_all, default=2048, help="补充指标取输出的前多少帧，all 表示全部")
    parser.add_argument("--diagnostic-variables", type=count_or_all, default=16, help="补充指标取输出的前多少列，all 表示全部")
    parser.add_argument("--review-weight", type=float, help="LLMEvaluator 的模型评分权重，默认为 0（只记录评语）")
    parser.add_argument("--log-level", type=str.upper, default="INFO",
                        choices=("DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL"),
                        help="终端与 run.log 的日志级别，DEBUG 显示每个操作和指标的详细日志")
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
    level = getattr(logging, args.log_level)
    configure_logging(run_dir / "run.log", level=level, force=True)
    # Operation timings are INFO records for the benchmark, but detailed output here.
    quiet_level = max(level, logging.WARNING)
    logging.getLogger("src.operations._timeout").setLevel(level if level == logging.DEBUG else quiet_level)
    for name in ("httpx", "httpcore", "openai"):
        logging.getLogger(name).setLevel(quiet_level)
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


def run_search(args, run_dir, progress):
    config = dict(vars(args))
    search = None
    status = "completed"
    try:
        write_json(run_dir / "config.json", config)
        data, config["input"] = load_segment(args)
        operations = {name: OPERATIONS[name] for name in args.operations}
        start, config["start_steps"] = load_start(args.start, args.start_callable, operations, args.operation_timeout)
        write_json(run_dir / "config.json", config)
        start_frame, stop_frame = config["input"]["frames"]
        frame_count, node_count = data.shape
        logging.info(f"输入就绪  |  {frame_count:,} 帧 × {node_count:,} 节点  |  原始帧 [{start_frame:,}, {stop_frame:,})")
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
        search.evolve(start=start, rounds=args.rounds, candidates_per_round=args.candidates_per_round, top_k=args.top_k, progress=progress)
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
            logging.info("最佳方案  |  得分 %.6g  |  第 %d 轮\n    流程  %s\n    参数  best.json",
                         best["score"], best["round"], pipeline)
            search.log_metric_comparison(winner)
        logging.info("搜索结果已保存  |  %s  |  有效方案 %d 个  |  问题记录 %d 条",
                     {"completed": "搜索完成", "interrupted": "已中断", "failed": "搜索失败"}[status], len(history), len(failures))
    if winner is not None and status != "interrupted":
        try:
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
