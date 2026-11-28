"""Optional model assessment of a candidate and its numerical evaluation."""

import json
import inspect
from textwrap import dedent
from .base_evaluator import BaseEvaluator, DataProcessor, Evaluation


class LLMEvaluator(BaseEvaluator):
    """Add an api.ask(messages) review to another evaluator's result."""

    def __init__(self, evaluator: BaseEvaluator, api, *, weight=0.0, context="", describe=None):
        super().__init__(evaluator.data)
        if not callable(getattr(api, "ask", None)):
            raise TypeError("api must provide ask(messages) -> str")
        if describe is not None and not callable(describe):
            raise TypeError("describe must be a function of the data processor")
        self.weight = float(weight)
        if not 0 <= self.weight <= 1:
            raise ValueError("weight must be in [0, 1]")
        self.evaluator = evaluator
        self.api = api
        self.context = context
        self.describe = self._description if describe is None else describe

    def check_validity(self, data_processor: DataProcessor) -> bool:
        return self.evaluator.check_validity(data_processor)

    def evaluate(self, data_processor: DataProcessor) -> Evaluation:
        numeric, details = self.evaluator.evaluate(data_processor)
        messages = [
            {"role": "system", "content": (
                "评估预处理方案对发现有意义动力学的合理性。结合方法描述和数值指标，"
                "考虑是否保留原始数据的信息、是否可能仅制造常量或周期规律。"
                '返回 JSON 对象，含 0 到 1 的数值 score 和简短理由 reason。')},
            {"role": "user", "content": json.dumps(
                {"context": self.context, "processor": self.describe(data_processor),
                 "evaluation": details}, ensure_ascii=False, default=str)},
        ]
        review = self._parse_review(self.api.ask(messages))
        if self.weight == 1:
            score = review["score"]
        else:
            score = (1 - self.weight) * numeric + self.weight * review["score"]
        return self.result(score, metric="llm_review", numeric=details,
                           review=review, review_weight=self.weight)

    @staticmethod
    def _description(processor):
        try:
            return dedent(inspect.getsource(processor)).strip()
        except (TypeError, OSError):
            return inspect.getdoc(processor) or getattr(processor, "__qualname__", type(processor).__name__)

    @staticmethod
    def _parse_review(reply):
        if not isinstance(reply, str):
            raise ValueError("api.ask must return a JSON string")
        lines = reply.strip().splitlines()
        if len(lines) >= 3 and lines[0].lower() in ("```json", "```") and lines[-1] == "```":
            reply = "\n".join(lines[1:-1])
        try:
            review = json.loads(reply)
        except ValueError as exc:
            raise ValueError("LLM review must be a JSON object with score and reason") from exc
        if not isinstance(review, dict):
            raise ValueError("LLM review must be a JSON object")
        value, reason = review.get("score"), review.get("reason")
        if type(value) not in (int, float) or not 0 <= value <= 1:
            raise ValueError("LLM review score must be a number in [0, 1]")
        if not isinstance(reason, str) or not reason.strip():
            raise ValueError("LLM review reason must be a nonempty string")
        return {"score": float(value), "reason": reason.strip()}

