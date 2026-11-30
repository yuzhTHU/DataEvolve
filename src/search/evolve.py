"""Search for preprocessing pipelines with model proposals and evaluator feedback."""

import json
import logging
import math
import inspect
import numpy as np
from itertools import islice
from copy import deepcopy
from pathlib import Path
from time import monotonic
from textwrap import shorten

from ..api import BaseAPI
from ..core import BrainNeuronData, Solution
from ..evaluator import BaseEvaluator, KaplanGlassEvaluator, RevisitCeilingEvaluator
from ..metrics.runtime import metric_error
from ..metrics.utils import integer
from ..operations import DEFAULT_OPERATION_TIMEOUT, OPERATIONS, OperationTimeout
from ..utils.deadline import timeout_seconds
from .report import fill_scalar_metrics, scalar_catalog
from .pipeline import build_processor, start_name
from .revisit_report import describe_pipeline


logger = logging.getLogger(__name__)


def _start_steps(start, operations):
    if start is None:
        return []
    if callable(start):
        return [{"op": start_name(operations)}]
    if isinstance(start, Path) or (isinstance(start, str) and start.lower().endswith(".json")):
        start = Path(start).read_text(encoding="utf-8")
    return json.loads(start) if isinstance(start, str) else deepcopy(start)


def _catalog_entry(name, operation, *, signature=None):
    json_parameters = []
    if signature is None:
        signature = inspect.signature(operation)
        json_parameters = [p.name for p in list(signature.parameters.values())[1:]
                           if p.kind in (p.POSITIONAL_OR_KEYWORD, p.KEYWORD_ONLY)]
    return {
        "name": name,
        "signature": f"{name}{signature}",
        "json_parameters": json_parameters,
        "docstring": inspect.getdoc(operation) or "",
    }


def _candidates(reply):
    if not isinstance(reply, str):
        raise ValueError("api.ask must return a JSON string")
    lines = reply.strip().splitlines()
    if len(lines) >= 3 and lines[0].lower() in ("```json", "```") and lines[-1] == "```":
        reply = "\n".join(lines[1:-1])
    try:
        obj = json.loads(reply)
    except json.JSONDecodeError as exc:
        fragment = reply[max(0, exc.pos - 30):exc.pos + 30]
        raise ValueError(f"Invalid JSON at line {exc.lineno}, column {exc.colno} near {fragment!r}. "
                         'Use a flat step object such as {"op":"name"} for a parameterless step.') from exc
    if not isinstance(obj, dict) or not isinstance(obj.get("candidates"), list) or not obj["candidates"]:
        raise ValueError("expected a JSON object with a nonempty 'candidates' list")
    return obj["candidates"]


def _score_failure(details):
    numeric = details.get("numeric", details)
    reason = numeric.get("reason")
    if reason == "No cell had enough complete nonzero traversals.":
        return "没有分箱记录到足够的重复穿越，可减少分箱数或增加帧数。"
    if reason:
        return reason
    errors = details.get("errors") or {}
    if errors:
        name, message = next(iter(errors.items()))
        return f"{name} · {message}"
    return f"评分指标 {numeric.get('metric', '')} 未产生有效数值。"


class DataProcessorEvolver:
    """Search a continuous segment with an evaluator bound to the same data.

    Supply operations={name: function} to choose the available matrix transforms.
    """

    def __init__(self, data, api: BaseAPI, evaluator: BaseEvaluator, *, operations=None,
                 operation_timeout=DEFAULT_OPERATION_TIMEOUT, bins=None, diagnostic_frames=2048, diagnostic_variables=16):
        if np.shape(data) != evaluator.data.shape:
            raise ValueError("data and the evaluator's input must have the same shape")
        self.data = evaluator.data
        self.api = api
        self.evaluator = evaluator
        self.operation_timeout = timeout_seconds(operation_timeout)
        self.operations = dict(OPERATIONS if operations is None else operations)
        self.history: list[Solution] = []
        self.failures: list[dict] = []
        numeric = getattr(evaluator, "evaluator", evaluator)
        self.diagnostics = dict(bins=getattr(numeric, "bins", 4) if bins is None else bins,
                                frames=diagnostic_frames, variables=diagnostic_variables)
        self.catalog = {} if isinstance(evaluator, RevisitCeilingEvaluator) else scalar_catalog()
        self.original = None
        self._tried = {}

    def _evaluate(self, generation, steps, processor):
        score, details, report = self.evaluator(processor)
        solution = Solution(generation, steps, score, details, processor, self.evaluator.measured_metrics(details),
                            details.get("errors", {}).copy())
        return solution, report

    def _complete_metrics(self, solution):
        try:
            fill_scalar_metrics(solution, self.evaluator, self.catalog, **self.diagnostics)
        except Exception as exc:
            logger.warning("补充指标失败（步骤 %s）：%s", solution.steps, exc)
            for group in self.catalog.values():
                for name in group:
                    if name not in solution.metrics:
                        solution.metrics[name] = math.nan
                        solution.metric_errors[name] = metric_error(exc)

    def log_metric_comparison(self, best):
        names = {name for group in self.catalog.values() for name in group}
        for solution in (self.original, best):
            if solution is not None:
                names.update(solution.metrics)

        rows = ["    指标                               原始          最佳  相对变化"]
        for name in sorted(names):
            readings = []
            reasons = []
            for label, solution in (("原始", self.original), ("最佳", best)):
                if solution is None or name not in solution.metrics:
                    readings.append("—")
                    reasons.append(f"{label} 不存在")
                    continue
                value = solution.metrics[name]
                if not math.isfinite(value):
                    readings.append("—")
                    reason = solution.metric_errors.get(name, "指标本身未定义")
                    reasons.append(f"{label} {reason}")
                else:
                    readings.append(f"{value:.8g}")
                    if label == "原始" and value == 0:
                        reasons.append("原始值为 0")

            if reasons:
                change = "—（" + "，".join(reasons) + "）"
            else:
                original = self.original.metrics[name]
                change = f"{(best.metrics[name] - original) / abs(original):+.2%}"
            rows.append(f"    {name:<26} {readings[0]:>12}  {readings[1]:>12}  {change}")
        logger.debug("最佳方案与原始输入的指标对照\n%s", "\n".join(rows))

    def get_prompt(self, topk_solutions, candidates_per_round=3, feedback=(), *, start=None):
        """Build the next API request from scored leaders and recent failures."""
        catalog = [_catalog_entry(name, operation) for name, operation in self.operations.items()]
        system_lines = [
            "为时间×节点的连续数据设计预处理方案，使动力学更可预测，同时保留原始活动的信息。",
            "第 0 轮是搜索起点。",
            "空步骤列表 [] 表示原样输入。",
            "从左到右组合操作。",
            "每个候选都必须是新方案。",
            "同轮候选也要互不相同。",
            "参考 top_solutions 的分数与指标。",
            "即使已有方案接近满分，也要至少改变一个操作、顺序或参数值。",
            "评分越高越好。",
            "避免靠过度平滑制造平凡信号。",
            "输入列数很大时优先考虑降低维数。",
            "按 candidates_requested 给出候选。",
            '只返回形如 {"candidates":[[{"op":"<操作名>","<参数名>":1}]]} 的 JSON。',
            "每个候选是有序步骤列表。",
            "op 使用 available_operations 中的 name。",
            "步骤是扁平 JSON 对象，只写 op 和 json_parameters 中需要的参数。无参步骤只含 op。",
            "data 由框架传递，步骤中省略这个键，包括 null 或占位字符串。默认参数也可省略。",
            "candidates 中恰好放入请求数量的数组，每个数组代表一个完整候选，即使只有一步也要用数组。",
            "避开 recently_tried 中的完整方案。每一步的维度和可用元数据以紧前一步的输出为准。",
        ]
        if {"smooth", "zscore"} <= self.operations.keys():
            system_lines.append('两个候选的格式示例：{"candidates":[[{"op":"zscore"}],'
                                '[{"op":"smooth","sigma":2},{"op":"zscore"}]]}。实际数量取 candidates_requested。')
        if callable(start):
            name = start_name(self.operations)
            function_name = getattr(start, "__name__", type(start).__name__)
            catalog.append(_catalog_entry(name, start, signature="(data)"))
            first_step = json.dumps({"op": name})
            system_lines.append(f"要沿用用户的起点函数 {function_name}，请以 {first_step} 作为第一步，再追加其他操作。")

        shape = list(self.data.shape)
        if len(shape) == 1:
            shape.append(1)
        solutions = [
            {"round": s.round, "steps": s.steps, "score": s.score,
             "details": {k: v for k, v in s.details.items() if k != "training_witness_formula"}}
            for s in topk_solutions
        ]
        header = [f"shape: {shape}"]
        if isinstance(self.data, BrainNeuronData):
            header.append(f"recording: {json.dumps(self.data.summary(), ensure_ascii=False, default=str)}")
        if isinstance(self.evaluator, KaplanGlassEvaluator):
            header.append(f"Kaplan–Glass 每个坐标分 {self.evaluator.bins} 箱，每格至少需要 "
                          f"{self.evaluator.min_visits} 次完整非零穿越；若无格子满足，可减少输出维数。")
        if isinstance(self.evaluator, RevisitCeilingEvaluator):
            header.append("目标是从当前处理后的状态预测下一帧增量。每个候选只在训练段评估。"
                          "score 是跨时段复访预测器实际达到的 witness_r2，越大越好。"
                          "ceiling.status 和 conservative_upper 表示复访数据支持的条件上界；"
                          "证据不足时 conservative_upper 会回退到 1。"
                          "优先探索保留足够长连续记录的低维状态，可以先试 1–3 个有物理意义的变量。"
                          "保留一个无时间滤波的空间方案作比较。分箱后若每个节点仍独占一箱，输出仅重排了输入。")
            if "causal_narrowband" in self.operations:
                header.append("因果窄带会把列数翻倍，优先在一维输入上尝试。滤波记忆本身可以产生容易预测的振荡。")
        weights = getattr(self.evaluator, "weights", None) or {}
        if weights.get("state_increment_r2", 0):
            header.append(f"weights: {json.dumps(weights, ensure_ascii=False)}")
            header.append("目标包含 state_increment_r2，按邻域一步增量方差估计当前状态可解释的增量方差比例。"
                          "尽量保留原始动态和全部帧，避免靠常量、极端平滑或人为制造振荡刷分。")
        user_lines = [
            *header,
            f"evaluator: {type(self.evaluator).__name__}",
            f"candidates_requested: {candidates_per_round}",
            "",
            "top_solutions:",
            json.dumps(solutions, ensure_ascii=False, indent=2, default=str),
            "",
            "last_round_failures:",
            json.dumps(feedback, ensure_ascii=False, indent=2, default=str),
            "",
        ]
        if self._tried:
            recent = islice(reversed(self._tried), 30)
            user_lines.extend(["recently_tried:", "[" + ",".join(recent) + "]", ""])
        user_lines.append("available_operations: " + json.dumps(catalog, ensure_ascii=False, indent=2))
        return [{"role": "system", "content": "\n".join(system_lines)},
                {"role": "user", "content": "\n".join(user_lines)}]

    def evolve(self, *, start=None, initial_candidates=(), rounds=5, candidates_per_round=3, top_k=3,
               progress=logger.debug) -> Solution:
        """Score the starts at round 0, then request candidates for each subsequent round.

        start accepts a JSON step list, JSON text, a .json file, or a callable h(data).
        With the default identity, initial_candidates can supply extra baseline step lists.
        Set rounds=0 to score all starting pipelines without requesting proposals.
        history holds finite scores. failures holds rejected trials and their reasons.
        """
        rounds = integer(rounds, "rounds", 0)
        candidates_per_round = integer(candidates_per_round, "candidates_per_round")
        top_k = integer(top_k, "top_k")
        self.original = None
        self.history.clear()
        self.failures.clear()
        self._tried.clear()
        leaders, feedback = [], []
        initial_candidates = list(initial_candidates)
        if start is not None and initial_candidates:
            raise ValueError("initial_candidates can only accompany the default identity start")
        candidates = [_start_steps(start, self.operations), *initial_candidates]
        callable_start = start if callable(start) else None
        for generation in range(rounds + 1):
            started = monotonic()
            label = f"第 {generation}/{rounds} 轮" if generation else "起点评估"
            first_failure = len(self.failures)
            if generation > 0:
                progress(f"{label} · 等待模型生成 {candidates_per_round} 个候选")
                messages = self.get_prompt(leaders, candidates_per_round, feedback, start=callable_start)
                request = getattr(self.api, "ask_json", self.api.ask)
                reply = request(messages)
                try:
                    candidates = _candidates(reply)
                    if len(candidates) != candidates_per_round:
                        self.failures.append({"round": generation, "error": f"Expected {candidates_per_round} candidate arrays, got {len(candidates)}."})
                except ValueError as exc:
                    candidates = []
                    self.failures.append({"round": generation, "error": str(exc)})

            round_solutions = []
            batch = candidates if generation == 0 else candidates[:candidates_per_round]
            for index, steps in enumerate(batch, 1):
                progress(f"{label} · 评估候选 {index}/{len(batch)}")
                try:
                    key = json.dumps(steps, sort_keys=True, ensure_ascii=False, separators=(",", ":"))
                    if key in self._tried:
                        if isinstance(self.evaluator, RevisitCeilingEvaluator):
                            raise ValueError("此方案已评估，参数和步骤均重复")
                        raise ValueError("this pipeline was already tried")
                    self._tried[key] = None
                    processor = build_processor(steps, self.operations, start=callable_start,
                                                operation_timeout=self.operation_timeout)
                    if not steps and self.original is not None:
                        solution = Solution(generation, steps, self.original.score, self.original.details,
                                            processor, self.original.metrics.copy(), self.original.metric_errors.copy())
                        report = self.evaluator.format_details(solution.details)
                    else:
                        solution, report = self._evaluate(generation, steps, processor)
                        if not steps:
                            self.original = solution
                    if not math.isfinite(solution.score):
                        logger.debug("%s候选 %d 评分无效，评估详情 %s", label, index, report)
                        reason = _score_failure(solution.details)
                        if isinstance(self.evaluator, RevisitCeilingEvaluator):
                            if "insufficient_time_blocks" in reason:
                                reason = (f"训练段有 {solution.details['n_pairs']} 对连续帧，按 {self.evaluator.block} 帧"
                                          "分块后可用的时间块不足。请增加帧数或缩短复访块长。")
                            elif "no_full_refinement" in reason:
                                dimension = solution.details["shape"][1]
                                reason = f"这 {dimension} 维输出缺少足够跨时段复访，建议先减少输出维数。"
                        self.failures.append({"round": generation, "steps": steps, "error": reason})
                        continue
                except OperationTimeout as exc:
                    self.failures.append({"round": generation, "steps": steps, "error": str(exc)})
                    continue
                except (ValueError, TypeError, ArithmeticError, LookupError) as exc:
                    self.failures.append({"round": generation, "steps": steps, "error": str(exc)})
                    if generation == 0 and start is not None:
                        raise ValueError(f"invalid search start: {exc}") from exc
                    continue
                round_solutions.append(solution)
                self.history.append(solution)

            if round_solutions:
                round_best = max(round_solutions, key=lambda s: s.score)
                if self.original is None:
                    identity = build_processor([], self.operations)
                    try:
                        self.original, _ = self._evaluate(0, [], identity)
                    except Exception as exc:
                        logger.warning("原始输入评分失败：%s", exc)
                        self.original = Solution(0, [], -math.inf, {}, identity)
                if self.catalog:
                    progress(f"{label} · 补充原始输入与本轮最佳方案的指标")
                    self._complete_metrics(self.original)
                    self._complete_metrics(round_best)
            leaders = sorted([*leaders, *round_solutions], key=lambda s: s.score, reverse=True)[:top_k]
            expected = candidates_per_round if generation else len(batch)
            summary = f"{label} · 有效 {len(round_solutions)}/{expected}"
            if leaders:
                best = leaders[0]
                metric = "最高训练预测 R²" if isinstance(self.evaluator, RevisitCeilingEvaluator) else "最高得分"
                summary += f" · {metric} {best.score:.6g}"
                if best.round == generation:
                    summary += f" · 领先方案 {describe_pipeline(best.steps)}"
            feedback = self.failures[first_failure:]
            if round_solutions:
                logger.info("%s", summary)
                logger.debug("%s最佳方案 %s，得分 %.8g，耗时 %.1f 秒，评估详情 %s",
                             label, round_best.steps, round_best.score, monotonic() - started, round_best.details)
            else:
                reason = shorten(feedback[0]["error"], width=140, placeholder="…")
                if not batch:
                    reason = "模型未给出可评估的候选列表"
                logger.warning("%s · %s", summary, reason)
            for problem in feedback:
                logger.debug("%s候选问题 %s", label, problem)

        if not leaders:
            raise RuntimeError(f"没有候选获得有效得分。{reason}")
        return leaders[0]
