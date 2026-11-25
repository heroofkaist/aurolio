import json
import tempfile
import unittest
from pathlib import Path

import httpx2

from aurolio.local_eval import evaluate, load_cases


class LocalEvaluationTests(unittest.TestCase):
    def load(self, data):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "cases.json"
            path.write_text(json.dumps(data))
            return load_cases(path)

    def test_preflight_rejects_duplicate_ids(self):
        case = {"id": "case", "question": "Ask", "context": ["ref"], "expected": "Answer"}
        with self.assertRaisesRegex(ValueError, "duplicate"):
            self.load([case, case])

    def test_exact_grading_bounded_prompt_and_paired_reporting(self):
        cases = self.load([
            {"id": "distinct", "question": "Ask", "context": ["ref"], "expected": "secret grade"},
            {"id": "duplicate", "question": "Query", "context": [
                {"text": "repeat", "pinned": True}, "repeat", "repeat", "other",
            ], "expected": "secret grade"},
        ])
        completions = []

        def respond(request):
            if request.url.path == "/api/version":
                return httpx2.Response(200, json={"version": "test"})
            if request.url.path == "/api/show":
                return httpx2.Response(200, json={"details": {"format": "gguf"}})
            if request.url.path == "/api/tags":
                return httpx2.Response(200, json={
                    "models": [{"name": "test:latest", "digest": "a" * 64}],
                })
            payload = json.loads(request.content)
            if not payload["messages"]:
                return httpx2.Response(200, json={"done_reason": "load"})
            completions.append(payload)
            self.assertNotIn("secret grade", str(payload))
            self.assertEqual(payload["format"]["required"], ["answer"])
            self.assertFalse(payload["truncate"])
            context_count = payload["messages"][1]["content"].count('"repeat"')
            correct = context_count != 2
            return httpx2.Response(200, json={
                "message": {"content": json.dumps({"answer": "secret grade" if correct else "other"})},
                "prompt_eval_count": 10 + context_count, "eval_count": 2,
                "done_reason": "stop", "done": True,
            })

        result = evaluate(cases, "test:latest", structured=True,
                          _transport=httpx2.MockTransport(respond))
        self.assertEqual(len(completions), 4)
        self.assertTrue(result["complete"])
        self.assertEqual(result["arms"]["baseline"]["passes"], 2)
        self.assertEqual(result["arms"]["deduplicate"]["passes"], 1)
        self.assertEqual(result["comparison"]["regressions"], 1)
        self.assertIsNone(result["comparison"]["estimated_cost_reduction_fraction"])
        self.assertNotIn("secret grade", json.dumps(result))

    def test_missing_usage_prevents_comparison(self):
        cases = self.load([{"id": "case", "question": "Ask", "context": ["note"], "expected": "yes"}])

        def respond(request):
            if request.url.path == "/api/version":
                return httpx2.Response(200, json={"version": "test"})
            if request.url.path == "/api/show":
                return httpx2.Response(200, json={"details": {"format": "gguf"}})
            if request.url.path == "/api/tags":
                return httpx2.Response(200, json={
                    "models": [{"name": "test:latest", "digest": "a" * 64}],
                })
            return httpx2.Response(200, json={"message": {"content": "yes"}})

        result = evaluate(cases, "test:latest", _transport=httpx2.MockTransport(respond))
        self.assertFalse(result["complete"])
        self.assertIsNone(result["comparison"])
        self.assertEqual(result["arms"]["baseline"]["attempts"], 1)
        self.assertEqual(result["arms"]["baseline"]["measurement_errors"], 1)

    def test_partial_reply_prevents_totals_for_both_arms(self):
        cases = self.load([{"id": "case", "question": "Ask", "context": [], "expected": "yes"}])
        replies = iter((True, False))

        def respond(request):
            if request.url.path == "/api/version":
                return httpx2.Response(200, json={"version": "test"})
            if request.url.path == "/api/show":
                return httpx2.Response(200, json={"details": {"format": "gguf"}})
            if request.url.path == "/api/tags":
                return httpx2.Response(200, json={
                    "models": [{"name": "test:latest", "digest": "a" * 64}],
                })
            if not json.loads(request.content)["messages"]:
                return httpx2.Response(200, json={"done_reason": "load"})
            return httpx2.Response(200, json={
                "message": {"content": "yes"}, "prompt_eval_count": 10, "eval_count": 1,
                "done": next(replies), "done_reason": "stop",
            })

        result = evaluate(cases, "test:latest", hourly_rate=2,
                          _transport=httpx2.MockTransport(respond))
        self.assertFalse(result["complete"])
        self.assertEqual(result["arms"]["baseline"]["passes"], 1)
        self.assertEqual(result["cases"][0]["deduplicate"]["measurement_error"], "IncompleteResponse")
        self.assertIsNone(result["arms"]["baseline"]["estimated_usd_per_success"])

    def test_cloud_model_is_rejected_before_a_completion(self):
        cases = self.load([{"id": "case", "question": "Ask", "context": [], "expected": "yes"}])

        def respond(request):
            if request.url.path == "/api/version":
                return httpx2.Response(200, json={"version": "test"})
            if request.url.path == "/api/tags":
                return httpx2.Response(200, json={
                    "models": [{"name": "test:latest", "digest": "a" * 64}],
                })
            if request.url.path == "/api/show":
                return httpx2.Response(200, json={
                    "remote_host": "https://ollama.com", "details": {"format": "gguf"},
                })
            self.fail("Hosted models must be rejected before the first completion")

        with self.assertRaisesRegex(ValueError, "locally stored"):
            evaluate(cases, "test:latest", _transport=httpx2.MockTransport(respond))
