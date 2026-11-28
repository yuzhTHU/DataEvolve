"""Model review of a preprocessing method and its numerical evaluation."""

import inspect
import json
from textwrap import dedent

from ._discovery import report_scope


@report_scope(None)
def describe_processor(processor):
    """Describe a callable by its source or docstring, or pass through a supplied description."""
    if not callable(processor):
        return processor
    try:
        return dedent(inspect.getsource(processor)).strip()
    except (TypeError, OSError):
        return inspect.getdoc(processor) or getattr(processor, "__qualname__", type(processor).__name__)


@report_scope("review")
def llm_review(processor, evaluation, *, api, context="", describe=describe_processor):
    """Ask the model for a score in [0, 1] and a reason, given a callable or a description."""
    messages = [
        {"role": "system", "content": (
            "评估预处理方案对发现有意义动力学的合理性。结合方法描述和数值指标，"
            "考虑是否保留原始数据的信息、是否可能仅制造常量或周期规律。"
            '返回 JSON 对象，含 0 到 1 的数值 score 和简短理由 reason。')},
        {"role": "user", "content": json.dumps(
            {"context": context, "processor": describe(processor),
             "evaluation": evaluation}, ensure_ascii=False, default=str)},
    ]
    return _parse_review(api.ask(messages))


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
