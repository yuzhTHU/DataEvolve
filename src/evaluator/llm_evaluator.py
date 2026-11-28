"""Optional model assessment of a candidate and its numerical evaluation."""

from ..metrics.llm_review import describe_processor, llm_review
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
        self.describe = describe_processor if describe is None else describe

    def check_validity(self, data_processor: DataProcessor) -> bool:
        return self.evaluator.check_validity(data_processor)

    def evaluate(self, data_processor: DataProcessor) -> Evaluation:
        numeric, details = self.evaluator.evaluate(data_processor)
        review = llm_review(data_processor, details, api=self.api, context=self.context, describe=self.describe)
        if self.weight == 1:
            score = review["score"]
        else:
            score = (1 - self.weight) * numeric + self.weight * review["score"]
        return self.result(score, metric="llm_review", numeric=details,
                           review=review, review_weight=self.weight)
