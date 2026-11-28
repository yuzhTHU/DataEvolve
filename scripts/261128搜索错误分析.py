"""Collect real evolve proposals and their outcomes on paired recording slices."""

import argparse
import json
import os
import sys
from concurrent.futures import ThreadPoolExecutor
from contextlib import redirect_stdout
from pathlib import Path
from time import sleep

import openai

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.api import InternAPI
from src.core import load_brain_neuron_data
from src.evaluator import KaplanGlassEvaluator
from src.operations import sample_nodes
from src.search import DataProcessorEvolver


def write_json(path, value):
    pending = path.with_suffix(".tmp")
    pending.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    pending.replace(path)


class ProposalLog:
    def __init__(self, request, directory):
        self.request = request
        self.directory = directory
        self.round = 0

    def ask(self, messages):
        self.round += 1
        path = self.directory / f"reply-{self.round:02}.json"
        if path.exists():
            saved = json.loads(path.read_text())
            if saved["messages"] != messages:
                raise ValueError(f"Prompt changed when resuming {path}")
            return saved["reply"]
        for attempt in range(4):
            try:
                reply = self.request(messages)
                break
            except (openai.RateLimitError, openai.APIConnectionError, openai.InternalServerError) as exc:
                if attempt == 3:
                    raise
                print(f"{path.parent.name}/{self.round}: {type(exc).__name__}; retry", flush=True)
                sleep(5 * 2**attempt)
        write_json(path, {"round": self.round, "messages": messages, "reply": reply})
        return reply


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path, help="One directory per experiment phase")
    parser.add_argument("--runs", type=int, default=20)
    parser.add_argument("--first", type=int, default=0)
    parser.add_argument("--rounds", type=int, default=10)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--output-mode", choices=("text", "json_object"), default="json_object",
                        help="Candidate response mode (use text to replay the original experiment)")
    args = parser.parse_args()
    with open(os.devnull, "w") as quiet, redirect_stdout(quiet):
        api = InternAPI(model="intern-s2", thinking_mode=False, timeout=90)
    request = api.ask_json if args.output_mode == "json_object" else api.ask
    source = load_brain_neuron_data(ROOT / "data/processed")

    def run(index):
        directory = args.directory / f"run-{index:02}"
        directory.mkdir(parents=True, exist_ok=True)
        start = index * 1350
        nodes = (8, 16, 32, 64)[index % 4]
        data = sample_nodes(source.select_frames(slice(start, start + 1024)), nodes, seed=index)
        config = {"frames": [start, start+1024], "nodes": nodes, "seed": index, "rounds": args.rounds,
                  "candidates_per_round": 3, "top_k": 3, "model": "intern-s2", "thinking": False,
                  "output_mode": args.output_mode,
                  "evaluator": "KaplanGlassEvaluator", "bins": 4, "start": [], "recording": data.summary()}
        config_path = directory / "config.json"
        if config_path.exists():
            previous = json.loads(config_path.read_text())
            previous_rounds = previous.pop("rounds")
            previous.setdefault("output_mode", "text")
            if previous_rounds > args.rounds or previous != {k: v for k, v in config.items() if k != "rounds"}:
                raise ValueError(f"Use a new directory for different search conditions: {directory}")
        write_json(config_path, config)
        log = ProposalLog(request, directory)
        search = DataProcessorEvolver(data, log, KaplanGlassEvaluator(data, bins=4))
        try:
            search.evolve(rounds=args.rounds, candidates_per_round=3, top_k=3)
        except RuntimeError as exc:
            if not str(exc).startswith("No pipeline received a finite score."):
                raise
            print(f"{directory.name}: no pipeline received a finite score", flush=True)
        scored = [{"round": s.round, "steps": s.steps, "score": s.score, "details": s.details}
                  for s in search.history]
        write_json(directory / "outcomes.json", {"scored": scored, "failures": search.failures})
        print(f"{directory.name} {log.round} replies, {len(scored)} scores, {len(search.failures)} failures", flush=True)

    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        list(pool.map(run, range(args.first, args.first + args.runs)))


if __name__ == "__main__":
    main()
