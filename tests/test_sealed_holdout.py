"""Regression tests for private grading inputs and frozen holdout identity."""
from __future__ import annotations

import hashlib
import json
import tempfile
import unittest
from pathlib import Path

import httpx2

from tokenpilot.benchmark.protocol import build_experiment_protocol, compute_source_tree_sha256


class SealedHoldoutTests(unittest.TestCase):
    def make_bundle(self, root: Path) -> Path:
        package = root / "candidate" / "src" / "sample"
        package.mkdir(parents=True)
        (package / "__init__.py").write_text("answer = 1\n", encoding="utf-8")
        grader = root / "private.py"
        grader.write_text(
            "import sys, unittest\nsys.path.insert(0, sys.argv[1])\n"
            "class Private(unittest.TestCase):\n"
            "    def test_behavior(self):\n"
            "        from sample import answer\n"
            "        self.assertEqual(answer, 2)\n"
            "unittest.main(argv=['private', 'Private.test_behavior'])\n",
            encoding="utf-8",
        )
        digest = hashlib.sha256(grader.read_bytes()).hexdigest()
        receipt = root / "receipt.json"
        receipt.write_text(json.dumps({
            "worker_sha256": digest,
            "tasks": [{
                "task_id": "sample-test", "verified": True, "grader_method": "test_behavior",
                "source_tree_sha256": compute_source_tree_sha256(root / "candidate", ("src/sample",)),
                "red": {"status": "assertion_failure", "tests_run": 1, "exit_code": 1, "revision": "a" * 40},
                "green": {"status": "passed", "tests_run": 1, "exit_code": 0, "revision": "b" * 40},
            }],
        }), encoding="utf-8")
        manifest = root / "bundle.json"
        manifest.write_text(json.dumps({
            "version": 1,
            "tasks": [{
                "task_id": "sample-test", "description": "Fix the numerical result.",
                "repo_name": "sample", "repo_upstream": "https://github.com/example/sample",
                "repo_license": "MIT", "repo_commit": "a" * 40, "fix_commit": "b" * 40,
                "source_dir": "candidate", "source_prefix": "src/sample",
                "target_file": "src/sample/__init__.py",
                "grader_path": "private.py", "grader_sha256": digest, "grader_method": "test_behavior",
                "audit_receipt_path": "receipt.json",
                "audit_receipt_sha256": hashlib.sha256(receipt.read_bytes()).hexdigest(),
            }],
        }), encoding="utf-8")
        return manifest

    def test_private_grader_and_source_are_frozen_separately(self):
        from tokenpilot.benchmark.sealed_holdout import load_sealed_tasks

        with tempfile.TemporaryDirectory() as directory:
            manifest = self.make_bundle(Path(directory))
            tasks = load_sealed_tasks(manifest)
            task = tasks["sample-test"]
            protocol = build_experiment_protocol(protocol_id="sealed-fixture", tasks=[task])
            self.assertFalse(protocol.validate_test_integrity(sealed_tasks=tasks))
            self.assertNotIn("private.py", protocol.tasks[0].test_command)
            self.assertEqual(task.sealed_grader.grade(task.repo_source), "assertion_failure")
            (task.repo_source / task.target_file).write_text("answer = 2\n", encoding="utf-8")
            self.assertEqual(task.sealed_grader.grade(task.repo_source), "passed")
            self.assertTrue(protocol.validate_test_integrity(sealed_tasks=tasks))
            (Path(directory) / "private.py").write_text("changed", encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "grader digest"):
                load_sealed_tasks(manifest)

    def test_source_root_cannot_contain_private_material(self):
        from tokenpilot.benchmark.sealed_holdout import load_sealed_tasks

        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            manifest = self.make_bundle(root)
            (root / "candidate" / "extra.py").write_text("hidden", encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "source tree contains"):
                load_sealed_tasks(manifest)


    def test_public_syntax_success_cannot_replace_hidden_behavior_check(self):
        from tokenpilot.benchmark.sealed_holdout import load_sealed_tasks
        from tokenpilot.ollama_agent import OllamaAgentConfig, OllamaTargetAgent

        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            task = load_sealed_tasks(self.make_bundle(root))["sample-test"]
            for value in (2, 3):
                target = task.repo_source / task.target_file
                target.write_text("answer = 1\n", encoding="utf-8")
                responses = iter((
                    {"name": "apply_patch", "arguments": {
                        "path": task.target_file, "target": "answer = 1", "replacement": f"answer = {value}",
                    }},
                    {"name": "run_tests", "arguments": {}},
                ))

                def respond(req, responses=responses):
                    request = req.read().decode()
                    self.assertNotIn("private.py", request)
                    self.assertNotIn("test_behavior", request)
                    self.assertFalse((task.repo_source / "private.py").exists())
                    return httpx2.Response(200, request=req, json={
                        "message": {"content": "", "tool_calls": [{"function": next(responses)}]},
                        "prompt_eval_count": 100, "eval_count": 20,
                    })

                config = OllamaAgentConfig(max_turns=2, allow_local_inference=True)
                with httpx2.Client(transport=httpx2.MockTransport(respond)) as client:
                    result = OllamaTargetAgent(config, http_client=client).run_task(
                        task_id=task.task_id, issue_description=task.description,
                        test_command=task.test_command, workspace=task.repo_source,
                        allowed_source_prefixes=task.allowed_source_prefixes,
                        sealed_grader=task.sealed_grader.grade,
                    )
                self.assertEqual(result.success, value == 2)
                self.assertEqual(result.task_output, "Private grader completed.")
