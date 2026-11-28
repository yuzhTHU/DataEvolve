"""Candidate generation requests native JSON output where the client supports it."""

import json
import unittest
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

from src.api import BaseAPI, InternAPI
from src.evaluator import WeightedEvaluator
from src.search import DataProcessorEvolver


class CandidateJSONModeTest(unittest.TestCase):
    def test_intern_candidate_request_and_ordinary_chat_use_separate_options(self):
        bad_name = "zscore},{"
        reply = json.dumps({"candidates": [[{"op": bad_name}], [{"op": "node_mean"}]]})
        with patch("src.api.intern_api.OpenAI") as factory:
            api = InternAPI(api_key="unit-test", thinking_mode=False)
        send = factory.return_value.chat.completions.create
        send.return_value.choices = [SimpleNamespace(message=SimpleNamespace(content=reply))]
        data = np.arange(12).reshape(6, 2)
        search = DataProcessorEvolver(data, api, WeightedEvaluator(data, {"mean": np.mean}))
        search.evolve(rounds=1, candidates_per_round=2)
        kwargs = send.call_args.kwargs
        self.assertEqual(kwargs["response_format"], {"type": "json_object"})
        self.assertEqual(kwargs["extra_body"], {"chat_template_kwargs": {"enable_thinking": False}})
        self.assertEqual([s.steps for s in search.history], [[], [{"op": "node_mean"}]])
        self.assertIn(bad_name, search.failures[0]["error"])
        api.ask([{"role": "user", "content": "Hello"}])
        self.assertNotIn("response_format", send.call_args.kwargs)

    def test_plain_client_uses_its_existing_ask_method(self):
        class PlainClient(BaseAPI):
            def ask(self, messages):
                return '{"candidates":[[{"op":"node_mean"}]]}'

        data = np.arange(12).reshape(6, 2)
        search = DataProcessorEvolver(data, PlainClient(), WeightedEvaluator(data, {"mean": np.mean}))
        winner = search.evolve(rounds=1, candidates_per_round=1)
        self.assertEqual(search.history[-1].steps, [{"op": "node_mean"}])
        self.assertEqual(winner.score, data.mean())
