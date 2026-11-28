"""Time preprocessing and each metric during real, feedback-driven evolve rounds."""
import argparse
import csv
import json
import logging
import os
from datetime import datetime
from pathlib import Path
import sys
from time import perf_counter

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.api import InternAPI
from src.core import load_brain_neuron_data
from src.evaluator import WeightedEvaluator
from src.metrics._timeout import MetricTimeout
from src.operations import DEFAULT_OPERATION_TIMEOUT, OperationTimeout
from src.utils.deadline import timeout_seconds
from src.search import DataProcessorEvolver, build_processor
from src.search.report import scoring_metrics
from src.utils import write_json

WEIGHTS = {"spectral_entropy": 1, "increment_r2": 1, "wayland": -1}
GUIDANCE = ("本实验的目标为 spectral_entropy + increment_r2 - wayland。每轮请探索三种输出规模："
            "一个保留全部节点的候选，一个中等维度候选（大约数百至数千列），一个强降维候选。"
            "请依据前轮反馈自行选择具体操作及参数。对 PCA 或聚类优先先缩减输入，再计算整数个分量或组。")


class Trace:
    def __init__(self, directory):
        self.path = directory / "events.jsonl"
        self.round = 0

    def record(self, event, **values):
        with self.path.open("a", encoding="utf-8") as stream:
            stream.write(json.dumps({"round": self.round, "event": event, **values},
                                    ensure_ascii=False, allow_nan=False) + "\n")


class OperationLog(logging.Handler):
    def __init__(self, trace):
        super().__init__()
        self.trace = trace

    def emit(self, record):
        if hasattr(record, "operation_timing"):
            self.trace.record("operation", **record.operation_timing)


class ProposalAPI:
    def __init__(self, trace, first_reply=None):
        self.trace = trace
        self.first_reply = first_reply
        self.client = InternAPI(model="intern-s2", thinking_mode=False)

    def ask(self, messages):
        self.trace.round += 1
        first, *rest = messages
        messages = [{**first, "content": first["content"] + "\n" + GUIDANCE}, *rest]
        start = perf_counter()
        replay = self.trace.round == 1 and self.first_reply is not None
        reply = self.first_reply if replay else self.client.ask_json(messages)
        self.trace.record("reply", source="saved model reply" if replay else "live",
                          seconds=perf_counter()-start, reply=reply)
        logging.info("round %s reply: %s", self.trace.round, reply)
        return reply

    ask_json = ask


class TimedEvaluator(WeightedEvaluator):
    def __init__(self, data, trace):
        metrics = scoring_metrics(4)
        super().__init__(data, {name: metrics[name] for name in WEIGHTS}, weights=WEIGHTS, metric_timeout=10)
        self.trace = trace

    def evaluate(self, processor):
        self.steps = json.loads(processor.__doc__)
        self.segment = 0
        self.trace.record("candidate", steps=self.steps)
        logging.info("round %s candidate %s", self.trace.round, self.steps)
        return super().evaluate(processor)

    def process(self, processor, *, validate=True):
        start = perf_counter()
        try:
            output = super().process(processor, validate=validate)
        except Exception as exc:
            self.trace.record("preprocess", steps=self.steps, seconds=perf_counter()-start,
                              status="operation_timeout" if isinstance(exc, OperationTimeout) else "preprocess_error",
                              error=str(exc))
            raise
        x = output.data
        self.trace.record("preprocess", steps=self.steps, seconds=perf_counter()-start, shape=list(x.shape),
                          dtype=str(x.dtype), c_contiguous=x.flags.c_contiguous, segments=len(output.segments))
        return output

    def _score_segment(self, x):
        self.segment += 1
        return super()._score_segment(x)

    def _measure_metric(self, name, metric, x):
        start = perf_counter()
        record = {"steps": self.steps, "segment": self.segment, "shape": list(x.shape), "metric": name}
        try:
            value = super()._measure_metric(name, metric, x)
            record.update(status="undefined" if value is None else "ok", value=value)
            return value
        except Exception as exc:
            record.update(status="timeout" if isinstance(exc, MetricTimeout) else "error", error=str(exc))
            raise
        finally:
            self.trace.record("metric", **record, seconds=perf_counter()-start)


def export_timings(directory):
    """One CSV row per measured metric and continuous segment, including failed calls."""
    fields = ("round", "candidate", "steps", "preprocess_s", "frames", "nodes",
              "dtype", "c_contiguous", "segment", "metric", "status", "score", "metric_s", "error")
    with (directory / "timings.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        candidate = 0
        for line in (directory / "events.jsonl").read_text(encoding="utf-8").splitlines():
            event = json.loads(line)
            if event["event"] == "candidate":
                candidate += 1
                last_operation = {}
            elif event["event"] == "operation":
                last_operation = event
            elif event["event"] == "preprocess":
                base = {"round": event["round"], "candidate": candidate,
                        "steps": json.dumps(event["steps"], ensure_ascii=False),
                        "preprocess_s": event["seconds"], "dtype": event.get("dtype"),
                        "c_contiguous": event.get("c_contiguous")}
                if "error" in event:
                    status = "operation_timeout" if last_operation.get("status") == "timeout" else "preprocess_error"
                    writer.writerow({**base, "status": event.get("status", status), "error": event["error"]})
            elif event["event"] == "metric":
                writer.writerow({**base, "frames": event["shape"][0], "nodes": event["shape"][1],
                                 "segment": event["segment"], "metric": event["metric"],
                                 "status": event["status"], "score": event.get("value"),
                                 "metric_s": event["seconds"], "error": event.get("error")})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rounds", type=int, default=4)
    parser.add_argument("--operation-timeout", type=timeout_seconds, default=DEFAULT_OPERATION_TIMEOUT)
    parser.add_argument("--first-reply", type=Path, help="Reuse the first real reply from an earlier events.jsonl")
    parser.add_argument("--replay", type=Path, help="Offline list of pipelines to remeasure with the same limits")
    parser.add_argument("--output", type=Path, default=ROOT / "results/scripts" / Path(__file__).stem /
                        datetime.now().strftime("%y%m%d-%H%M%S-%f"))
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s",
                        handlers=[logging.FileHandler(args.output / "run.log"), logging.StreamHandler()])
    data = load_brain_neuron_data(ROOT / "data/processed")
    trace = Trace(args.output)
    evaluator = TimedEvaluator(data, trace)
    logging.getLogger("src.operations._timeout").addHandler(OperationLog(trace))
    write_json(args.output / "config.json", {"shape": list(data.shape), "weights": WEIGHTS, "seconds_per_metric": 10,
               "seconds_per_operation": args.operation_timeout, "first_reply_source": args.first_reply,
               "gpu": os.getenv("CUDA_VISIBLE_DEVICES"), "model": None if args.replay else "intern-s2",
               "rounds": None if args.replay else args.rounds, "candidates_per_round": 3, "start": [],
               "guidance": None if args.replay else GUIDANCE, "replay": args.replay})
    if args.replay:
        for steps in json.loads(args.replay.read_text()):
            try:
                evaluator(build_processor(steps, operation_timeout=args.operation_timeout))
            except (TimeoutError, ValueError, TypeError, ArithmeticError, LookupError) as exc:
                trace.record("rejected", steps=steps, error=str(exc))
        export_timings(args.output)
        return

    first_reply = None
    if args.first_reply:
        events = map(json.loads, args.first_reply.read_text().splitlines())
        first_reply = next(e["reply"] for e in events if e["event"] == "reply" and e["round"] == 1)
    search = DataProcessorEvolver(data, ProposalAPI(trace, first_reply), evaluator,
                                  operation_timeout=args.operation_timeout)
    try:
        best = search.evolve(rounds=args.rounds, candidates_per_round=3)
        write_json(args.output / "best.json", best.steps)
    finally:
        write_json(args.output / "outcomes.json", {"scored": [
            {"round": s.round, "steps": s.steps, "score": s.score, "details": s.details} for s in search.history
        ], "failures": search.failures})
        if trace.path.exists():
            export_timings(args.output)


if __name__ == "__main__":
    main()
