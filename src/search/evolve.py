"""Search for preprocessing pipelines with model proposals and evaluator feedback."""

import json
import logging
import math
import inspect
import numpy as np
from copy import deepcopy
from dataclasses import dataclass, field
from pathlib import Path

from ..api import BaseAPI
from ..core import BrainNeuronData
from ..evaluator import BaseEvaluator
from ..evaluator.base_evaluator import DataProcessor
from ..metrics.utils import integer
from ..operations import OPERATIONS
from .pipeline import build_processor, start_name


logger = logging.getLogger(__name__)


@dataclass
class Solution:
    round: int
    steps: list[dict]
    score: float
    details: dict
    processor: DataProcessor = field(repr=False)


def _start_steps(start, operations):
    if start is None:
        return []
    if callable(start):
        return [{"op": start_name(operations)}]
    if isinstance(start, Path) or (isinstance(start, str) and start.lower().endswith(".json")):
        start = Path(start).read_text(encoding="utf-8")
    return json.loads(start) if isinstance(start, str) else deepcopy(start)


def _catalog_entry(name, operation, *, signature=None):
    if signature is None:
        signature = inspect.signature(operation)
    return {
        "name": name,
        "signature": f"{name}{signature}",
        "docstring": inspect.getdoc(operation) or "",
    }


def _candidates(reply):
    if not isinstance(reply, str):
        raise ValueError("api.ask must return a JSON string")
    lines = reply.strip().splitlines()
    if len(lines) >= 3 and lines[0].lower() in ("```json", "```") and lines[-1] == "```":
        reply = "\n".join(lines[1:-1])
    obj = json.loads(reply)
    if not isinstance(obj, dict) or not isinstance(obj.get("candidates"), list) or not obj["candidates"]:
        raise ValueError("expected a JSON object with a nonempty 'candidates' list")
    return obj["candidates"]


class DataProcessorEvolver:
    """Search a continuous segment with an evaluator bound to the same data.

    Supply operations={name: function} to choose the available matrix transforms.
    """

    def __init__(self, data, api: BaseAPI, evaluator: BaseEvaluator, *, operations=None):
        if np.shape(data) != evaluator.data.shape:
            raise ValueError("data and the evaluator's input must have the same shape")
        self.data = evaluator.data
        self.api = api
        self.evaluator = evaluator
        self.operations = dict(OPERATIONS if operations is None else operations)
        self.history: list[Solution] = []
        self.failures: list[dict] = []

    def get_prompt(self, topk_solutions, candidates_per_round=3, feedback=(), *, start=None):
        """Build the next API request from scored leaders and recent failures."""
        score = f"{topk_solutions[0].score:.8g}" if topk_solutions else "未定义"
        logger.info(f"请求下一轮候选，累计有效方案 {len(self.history)} 个，当前最高分 {score}")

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
            "参数名与对应的 signature 一致。",
            "data 由系统传入。",
        ]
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
            {"round": s.round, "steps": s.steps, "score": s.score, "details": s.details}
            for s in topk_solutions
        ]
        header = [f"shape: {shape}"]
        if isinstance(self.data, BrainNeuronData):
            header.append(f"recording: {json.dumps(self.data.summary(), ensure_ascii=False, default=str)}")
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
            "available_operations: " + json.dumps(catalog, ensure_ascii=False, indent=2),
        ]
        return [{"role": "system", "content": "\n".join(system_lines)},
                {"role": "user", "content": "\n".join(user_lines)}]

    def evolve(self, *, start=None, rounds=5, candidates_per_round=3, top_k=3) -> Solution:
        """Score the start at round 0, then request candidates for each subsequent round.

        start accepts a JSON step list, JSON text, a .json file, or a callable h(data).
        The default is the identity. Set rounds=0 to evaluate just the start.
        history holds finite scores. failures holds rejected trials and their reasons.
        """
        rounds = integer(rounds, "rounds", 0)
        candidates_per_round = integer(candidates_per_round, "candidates_per_round")
        top_k = integer(top_k, "top_k")
        self.history.clear()
        self.failures.clear()
        leaders, feedback, seen = [], [], set()
        candidates = [_start_steps(start, self.operations)]
        callable_start = start if callable(start) else None
        for generation in range(rounds + 1):
            if generation > 0:
                messages = self.get_prompt(leaders, candidates_per_round, feedback, start=callable_start)
                reply = self.api.ask(messages)
                feedback = []
                try:
                    candidates = _candidates(reply)
                except ValueError as exc:
                    candidates = []
                    feedback.append({"error": str(exc)})

            for steps in candidates[:candidates_per_round]:
                try:
                    key = json.dumps(steps, sort_keys=True)
                    if key in seen:
                        raise ValueError("this pipeline was already tried")
                    seen.add(key)
                    processor = build_processor(steps, self.operations, start=callable_start)
                    score, details, report = self.evaluator(processor)
                    if not math.isfinite(score):
                        feedback.append({"steps": steps, "error": f"undefined score: {report}"})
                        continue
                except (ValueError, TypeError, ArithmeticError, LookupError) as exc:
                    if generation == 0 and start is not None:
                        raise ValueError(f"invalid search start: {exc}") from exc
                    feedback.append({"steps": steps, "error": str(exc)})
                    continue
                solution = Solution(generation, steps, score, details, processor)
                self.history.append(solution)
                leaders.append(solution)

            leaders = sorted(leaders, key=lambda s: s.score, reverse=True)[:top_k]
            self.failures.extend({"round": generation, **item} for item in feedback)

        if not leaders:
            raise RuntimeError(f"No pipeline received a finite score. Last round: {feedback}")
        return leaders[0]
