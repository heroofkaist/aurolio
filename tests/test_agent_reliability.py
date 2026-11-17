"""Comprehensive regression tests for TokenPilot coding agent reliability, tool discipline,
pythonic call extraction, bounded recovery, task repair, and independent grading integrity.
"""
from __future__ import annotations

import json
import shutil
import tempfile
import unittest
from pathlib import Path

import httpx2

from tokenpilot.benchmark.protocol import (
    ExperimentProtocol,
)
from tokenpilot.benchmark.tasks import (
    RSA_REPO_SOURCE,
    TASK_ASSERT_INT,
    TASK_BYTE_SIZE,
)
from tokenpilot.ollama_agent import (
    CODING_AGENT_SYSTEM_PROMPT,
    CODING_AGENT_SYSTEM_PROMPT_V1,
    RELIABLE_CODING_AGENT_SYSTEM_PROMPT,
    OllamaAgentConfig,
    OllamaTargetAgent,
    _extract_pythonic_calls,
    _extract_tool_calls,
)


class AgentReliabilityTests(unittest.TestCase):
    def setUp(self) -> None:
        self.temp_dir = tempfile.TemporaryDirectory()
        self.workspace = Path(self.temp_dir.name)
        (self.workspace / "main.py").write_text("x = 1\n", encoding="utf-8")
        self.test_command = ["python3", "-c", "with open('main.py') as f: assert 'x = 2' in f.read()"]

    def tearDown(self) -> None:
        self.temp_dir.cleanup()

    def test_system_prompt_tool_discipline(self) -> None:
        """Verify prompt configuration, versioning, and tool discipline rules."""
        self.assertEqual(CODING_AGENT_SYSTEM_PROMPT, RELIABLE_CODING_AGENT_SYSTEM_PROMPT)
        self.assertIn("Mandatory Execution Sequence", RELIABLE_CODING_AGENT_SYSTEM_PROMPT)
        self.assertIn("Tool Call Discipline", RELIABLE_CODING_AGENT_SYSTEM_PROMPT)
        self.assertIn("output ONLY the tool call", RELIABLE_CODING_AGENT_SYSTEM_PROMPT)
        # Ensure historical V1 is preserved for backwards hash checks
        self.assertIn("Workflow:", CODING_AGENT_SYSTEM_PROMPT_V1)
        self.assertNotEqual(CODING_AGENT_SYSTEM_PROMPT_V1, RELIABLE_CODING_AGENT_SYSTEM_PROMPT)

    def test_long_response_without_tool_triggers_recovery(self) -> None:
        """Verify that 2000 output tokens without tool call triggers bounded recovery."""
        turn_count = 0

        def responder(request: httpx2.Request) -> httpx2.Response:
            nonlocal turn_count
            turn_count += 1
            body = json.loads(request.content.decode("utf-8"))
            msgs = body.get("messages", [])

            if turn_count == 1:
                # Turn 1: 2000 tokens of discursive thoughts, no tool calls
                return httpx2.Response(
                    200,
                    request=request,
                    json={
                        "model": "qwen3:4b",
                        "message": {
                            "role": "assistant",
                            "content": "<think>" + ("thinking " * 500) + "</think>\nI should solve this soon.",
                        },
                        "prompt_eval_count": 100,
                        "eval_count": 2000,
                        "done_reason": "stop",
                        "total_duration": 1_000_000_000,
                    },
                )
            elif turn_count == 2:
                # Verify recovery prompt was injected
                last_msg = msgs[-1]
                self.assertEqual(last_msg["role"], "user")
                self.assertIn("No tool was called", last_msg["content"])
                # Turn 2: Agent responds with patch and test
                return httpx2.Response(
                    200,
                    request=request,
                    json={
                        "model": "qwen3:4b",
                        "message": {
                            "role": "assistant",
                            "content": "",
                            "tool_calls": [
                                {
                                    "id": "c1",
                                    "function": {
                                        "name": "apply_patch",
                                        "arguments": {
                                            "path": "main.py",
                                            "target": "x = 1\n",
                                            "replacement": "x = 2\n",
                                        },
                                    },
                                },
                                {
                                    "id": "c2",
                                    "function": {
                                        "name": "run_tests",
                                        "arguments": {},
                                    },
                                },
                            ],
                        },
                        "prompt_eval_count": 2200,
                        "eval_count": 40,
                        "done_reason": "stop",
                        "total_duration": 500_000_000,
                    },
                )
            raise AssertionError(f"Unexpected turn {turn_count}")

        client = httpx2.Client(transport=httpx2.MockTransport(responder))
        config = OllamaAgentConfig(max_turns=6, allow_local_inference=True)
        agent = OllamaTargetAgent(config, http_client=client)

        run = agent.run_task(
            task_id="test-no-tool-recovery",
            issue_description="Update x to 2",
            test_command=self.test_command,
            workspace=self.workspace,
        )

        self.assertTrue(run.success)
        self.assertEqual(run.turns, 2)
        self.assertEqual(run.recovery_attempts, 1)
        self.assertEqual(len(run.turn_diagnostics), 2)
        diag1 = run.turn_diagnostics[0]
        self.assertTrue(diag1.is_recovery)
        self.assertEqual(diag1.recovery_for, "no_tool_called")
        self.assertEqual(diag1.stop_reason, "recovering_from_no_tool")
        client.close()

    def test_truncated_generation_triggers_recovery(self) -> None:
        """Verify that done_reason == 'length' without tool call triggers recovery without immediate abort."""
        turn_count = 0

        def responder(request: httpx2.Request) -> httpx2.Response:
            nonlocal turn_count
            turn_count += 1
            body = json.loads(request.content.decode("utf-8"))
            msgs = body.get("messages", [])

            if turn_count == 1:
                # Truncated by token limit
                return httpx2.Response(
                    200,
                    request=request,
                    json={
                        "model": "qwen3:4b",
                        "message": {
                            "role": "assistant",
                            "content": "<think>" + ("reasoning " * 800),  # truncated
                        },
                        "prompt_eval_count": 200,
                        "eval_count": 4096,
                        "done_reason": "length",
                        "total_duration": 2_000_000_000,
                    },
                )
            elif turn_count == 2:
                # Recovery prompt received
                last_msg = msgs[-1]
                self.assertEqual(last_msg["role"], "user")
                self.assertIn("truncated by the token limit", last_msg["content"])
                return httpx2.Response(
                    200,
                    request=request,
                    json={
                        "model": "qwen3:4b",
                        "message": {
                            "role": "assistant",
                            "content": "",
                            "tool_calls": [
                                {
                                    "id": "c1",
                                    "function": {
                                        "name": "apply_patch",
                                        "arguments": {
                                            "path": "main.py",
                                            "target": "x = 1\n",
                                            "replacement": "x = 2\n",
                                        },
                                    },
                                },
                                {
                                    "id": "c2",
                                    "function": {
                                        "name": "run_tests",
                                        "arguments": {},
                                    },
                                },
                            ],
                        },
                        "prompt_eval_count": 4350,
                        "eval_count": 50,
                        "done_reason": "stop",
                        "total_duration": 400_000_000,
                    },
                )
            raise AssertionError(f"Unexpected turn {turn_count}")

        client = httpx2.Client(transport=httpx2.MockTransport(responder))
        config = OllamaAgentConfig(max_turns=6, allow_local_inference=True)
        agent = OllamaTargetAgent(config, http_client=client)

        run = agent.run_task(
            task_id="test-truncation-recovery",
            issue_description="Update x to 2",
            test_command=self.test_command,
            workspace=self.workspace,
        )

        self.assertTrue(run.success)
        self.assertEqual(run.turns, 2)
        self.assertEqual(run.recovery_attempts, 1)
        diag1 = run.turn_diagnostics[0]
        self.assertTrue(diag1.is_recovery)
        self.assertEqual(diag1.recovery_for, "generation_truncated")
        self.assertEqual(diag1.stop_reason, "recovering_from_truncation")
        client.close()

    def test_repeated_truncation_fails_closed(self) -> None:
        """Verify that repeated truncation exceeding max_truncation_recoveries terminates with failure."""
        turn_count = 0

        def responder(request: httpx2.Request) -> httpx2.Response:
            nonlocal turn_count
            turn_count += 1
            return httpx2.Response(
                200,
                request=request,
                json={
                    "model": "qwen3:4b",
                    "message": {
                        "role": "assistant",
                        "content": "thinking... " * 100,
                    },
                    "prompt_eval_count": 100,
                    "eval_count": 4096,
                    "done_reason": "length",
                    "total_duration": 1_000_000_000,
                },
            )

        client = httpx2.Client(transport=httpx2.MockTransport(responder))
        # max_truncation_recoveries=1 means 1 recovery attempt allowed (turn 1 truncated -> recovery -> turn 2 truncated -> fails)
        config = OllamaAgentConfig(max_turns=6, max_truncation_recoveries=1, allow_local_inference=True)
        agent = OllamaTargetAgent(config, http_client=client)

        run = agent.run_task(
            task_id="test-repeated-truncation",
            issue_description="Update x to 2",
            test_command=self.test_command,
            workspace=self.workspace,
        )

        self.assertFalse(run.success)
        self.assertEqual(run.failure_reason, "generation_truncated")
        self.assertEqual(run.turns, 2)
        self.assertEqual(run.recovery_attempts, 1)
        self.assertEqual(run.turn_diagnostics[1].stop_reason, "truncated_generation")
        client.close()

    def test_invalid_tool_arguments_bounded_recovery(self) -> None:
        """Verify that invalid tool argument errors allow bounded recovery then fail closed."""
        turn_count = 0

        def responder(request: httpx2.Request) -> httpx2.Response:
            nonlocal turn_count
            turn_count += 1
            if turn_count == 1:
                # Bad patch target
                return httpx2.Response(
                    200,
                    request=request,
                    json={
                        "model": "qwen3:4b",
                        "message": {
                            "role": "assistant",
                            "tool_calls": [
                                {
                                    "id": "c1",
                                    "function": {
                                        "name": "apply_patch",
                                        "arguments": {
                                            "path": "main.py",
                                            "target": "nonexistent text",
                                            "replacement": "x = 2\n",
                                        },
                                    },
                                }
                            ],
                        },
                        "prompt_eval_count": 50,
                        "eval_count": 30,
                        "done_reason": "stop",
                    },
                )
            elif turn_count == 2:
                # Correct patch target
                return httpx2.Response(
                    200,
                    request=request,
                    json={
                        "model": "qwen3:4b",
                        "message": {
                            "role": "assistant",
                            "tool_calls": [
                                {
                                    "id": "c2",
                                    "function": {
                                        "name": "apply_patch",
                                        "arguments": {
                                            "path": "main.py",
                                            "target": "x = 1\n",
                                            "replacement": "x = 2\n",
                                        },
                                    },
                                },
                                {
                                    "id": "c3",
                                    "function": {
                                        "name": "run_tests",
                                        "arguments": {},
                                    },
                                },
                            ],
                        },
                        "prompt_eval_count": 100,
                        "eval_count": 40,
                        "done_reason": "stop",
                    },
                )
            raise AssertionError(f"Unexpected turn {turn_count}")

        client = httpx2.Client(transport=httpx2.MockTransport(responder))
        config = OllamaAgentConfig(max_turns=6, allow_local_inference=True)
        agent = OllamaTargetAgent(config, http_client=client)

        run = agent.run_task(
            task_id="test-arg-recovery",
            issue_description="Update x to 2",
            test_command=self.test_command,
            workspace=self.workspace,
        )

        self.assertTrue(run.success)
        self.assertEqual(run.turns, 2)
        self.assertEqual(run.failed_tool_calls, 1)
        self.assertEqual(run.recovery_attempts, 1)
        client.close()

    def test_invalid_tool_arguments_exceeded_fails_closed(self) -> None:
        """Verify that consecutive invalid tool calls exceeding limit fail closed."""
        def bad_tool_caller(request: httpx2.Request) -> httpx2.Response:
            return httpx2.Response(
                200,
                request=request,
                json={
                    "model": "qwen3:4b",
                    "message": {
                        "role": "assistant",
                        "tool_calls": [
                            {
                                "id": "c_bad",
                                "function": {
                                    "name": "apply_patch",
                                    "arguments": {
                                        "path": "main.py",
                                        "target": "bad_target_text",
                                        "replacement": "x = 2\n",
                                    },
                                },
                            }
                        ],
                    },
                    "prompt_eval_count": 50,
                    "eval_count": 20,
                    "done_reason": "stop",
                },
            )

        client = httpx2.Client(transport=httpx2.MockTransport(bad_tool_caller))
        # max_invalid_arg_recoveries = 2
        config = OllamaAgentConfig(max_turns=6, max_invalid_arg_recoveries=2, allow_local_inference=True)
        agent = OllamaTargetAgent(config, http_client=client)

        run = agent.run_task(
            task_id="test-arg-exhaustion",
            issue_description="Update x to 2",
            test_command=self.test_command,
            workspace=self.workspace,
        )

        self.assertFalse(run.success)
        self.assertEqual(run.failure_reason, "invalid_tool_arguments")
        self.assertEqual(run.turns, 2)
        client.close()

    def test_pythonic_tool_call_extraction(self) -> None:
        """Verify extraction of python function call syntax and unclosed <tool_call> tags."""
        # 1. Standard pythonic call with keyword args
        text1 = 'Here is the patch:\napply_patch(path="main.py", target="x = 1\\n", replacement="x = 2\\n")\nrun_tests()'
        calls1 = _extract_pythonic_calls(text1)
        self.assertEqual(len(calls1), 2)
        self.assertEqual(calls1[0]["function"]["name"], "apply_patch")
        self.assertEqual(calls1[0]["function"]["arguments"]["path"], "main.py")
        self.assertEqual(calls1[1]["function"]["name"], "run_tests")

        # 2. Positional arguments
        text2 = 'read_file("CATALOG.md")'
        calls2 = _extract_pythonic_calls(text2)
        self.assertEqual(len(calls2), 1)
        self.assertEqual(calls2[0]["function"]["name"], "read_file")
        self.assertEqual(calls2[0]["function"]["arguments"]["path"], "CATALOG.md")

        # 3. Triple-quoted multiline string arguments
        text3 = '''apply_patch(path="main.py", target="""x = 1""", replacement="""x = 2""")'''
        calls3 = _extract_pythonic_calls(text3)
        self.assertEqual(len(calls3), 1)
        self.assertEqual(calls3[0]["function"]["name"], "apply_patch")
        self.assertEqual(calls3[0]["function"]["arguments"]["replacement"], "x = 2")

        # 4. _extract_tool_calls fallback to pythonic
        msg = {"role": "assistant", "content": "I will fix the bug now.\napply_patch(path='main.py', target='x = 1\\n', replacement='x = 2\\n')"}
        extracted = _extract_tool_calls(msg)
        self.assertEqual(len(extracted), 1)
        self.assertEqual(extracted[0]["function"]["name"], "apply_patch")
        self.assertEqual(extracted[0]["function"]["arguments"]["path"], "main.py")

        # 5. Unclosed <tool_call> tag
        unclosed_msg = {
            "role": "assistant",
            "content": '<tool_call>\n{"name": "apply_patch", "arguments": {"path": "main.py", "target": "x = 1\\n", "replacement": "x = 2\\n"}}',
        }
        unclosed_calls = _extract_tool_calls(unclosed_msg)
        self.assertEqual(len(unclosed_calls), 1)
        self.assertEqual(unclosed_calls[0]["function"]["name"], "apply_patch")
        self.assertEqual(unclosed_calls[0]["function"]["arguments"]["path"], "main.py")

    def test_reliable_agent_solves_training_task(self) -> None:
        """End-to-end solve test on training task rsa-assert-int-bool."""
        ws_dir = tempfile.TemporaryDirectory()
        workspace = Path(ws_dir.name)
        shutil.copytree(RSA_REPO_SOURCE, workspace, dirs_exist_ok=True)

        task = TASK_ASSERT_INT
        turn_idx = 0

        def training_task_responder(request: httpx2.Request) -> httpx2.Response:
            nonlocal turn_idx
            turn_idx += 1
            if turn_idx == 1:
                # Locate & read file
                return httpx2.Response(
                    200,
                    request=request,
                    json={
                        "model": "qwen3:4b",
                        "message": {
                            "role": "assistant",
                            "content": "",
                            "tool_calls": [
                                {
                                    "id": "c1",
                                    "function": {
                                        "name": "read_file",
                                        "arguments": {"path": "rsa/core.py", "start_line": 20, "end_line": 35},
                                    },
                                }
                            ],
                        },
                        "prompt_eval_count": 300,
                        "eval_count": 25,
                        "done_reason": "stop",
                    },
                )
            elif turn_idx == 2:
                # Patch rsa/core.py to reject bool before int, then run tests
                return httpx2.Response(
                    200,
                    request=request,
                    json={
                        "model": "qwen3:4b",
                        "message": {
                            "role": "assistant",
                            "content": "",
                            "tool_calls": [
                                {
                                    "id": "c2",
                                    "function": {
                                        "name": "apply_patch",
                                        "arguments": {
                                            "path": "rsa/core.py",
                                            "target": "    if isinstance(var, int):\n        return\n",
                                            "replacement": "    if isinstance(var, bool):\n        raise TypeError('%s must be an integer, not a boolean' % name)\n    if isinstance(var, int):\n        return\n",
                                        },
                                    },
                                },
                                {
                                    "id": "c3",
                                    "function": {
                                        "name": "run_tests",
                                        "arguments": {},
                                    },
                                },
                            ],
                        },
                        "prompt_eval_count": 600,
                        "eval_count": 50,
                        "done_reason": "stop",
                    },
                )
            raise AssertionError(f"Unexpected turn {turn_idx}")

        client = httpx2.Client(transport=httpx2.MockTransport(training_task_responder))
        config = OllamaAgentConfig(max_turns=8, allow_local_inference=True)
        agent = OllamaTargetAgent(config, http_client=client)

        run = agent.run_task(
            task_id=task.task_id,
            issue_description=task.description,
            test_command=task.test_command,
            workspace=workspace,
            allowed_source_prefixes=task.allowed_source_prefixes,
            trusted_test_source=RSA_REPO_SOURCE,
        )

        self.assertTrue(run.success, f"Run failed: {run.failure_reason}, output: {run.task_output}")
        self.assertEqual(run.task_id, "rsa-assert-int-bool")
        self.assertTrue(run.integrity_verified)
        self.assertIn("rsa/core.py", run.modified_files)
        client.close()
        ws_dir.cleanup()

    def test_reliable_agent_solves_validation_task(self) -> None:
        """End-to-end solve test on validation task rsa-byte-size-negative."""
        ws_dir = tempfile.TemporaryDirectory()
        workspace = Path(ws_dir.name)
        shutil.copytree(RSA_REPO_SOURCE, workspace, dirs_exist_ok=True)

        task = TASK_BYTE_SIZE
        turn_idx = 0

        def validation_task_responder(request: httpx2.Request) -> httpx2.Response:
            nonlocal turn_idx
            turn_idx += 1
            if turn_idx == 1:
                return httpx2.Response(
                    200,
                    request=request,
                    json={
                        "model": "qwen3:4b",
                        "message": {
                            "role": "assistant",
                            "content": "",
                            "tool_calls": [
                                {
                                    "id": "c1",
                                    "function": {
                                        "name": "read_file",
                                        "arguments": {"path": "rsa/common.py", "start_line": 20, "end_line": 40},
                                    },
                                }
                            ],
                        },
                        "prompt_eval_count": 250,
                        "eval_count": 25,
                        "done_reason": "stop",
                    },
                )
            elif turn_idx == 2:
                # Patch rsa/common.py byte_size to reject negative integers, then run tests
                return httpx2.Response(
                    200,
                    request=request,
                    json={
                        "model": "qwen3:4b",
                        "message": {
                            "role": "assistant",
                            "content": "",
                            "tool_calls": [
                                {
                                    "id": "c2",
                                    "function": {
                                        "name": "apply_patch",
                                        "arguments": {
                                            "path": "rsa/common.py",
                                            "target": "def byte_size(number: int) -> int:\n    \"\"\"\n    Returns the number of bytes required to hold a specific long number.\n",
                                            "replacement": "def byte_size(number: int) -> int:\n    if number < 0:\n        raise ValueError('Negative numbers cannot be used with byte_size')\n    \"\"\"\n    Returns the number of bytes required to hold a specific long number.\n",
                                        },
                                    },
                                },
                                {
                                    "id": "c3",
                                    "function": {
                                        "name": "run_tests",
                                        "arguments": {},
                                    },
                                },
                            ],
                        },
                        "prompt_eval_count": 550,
                        "eval_count": 50,
                        "done_reason": "stop",
                    },
                )
            raise AssertionError(f"Unexpected turn {turn_idx}")

        client = httpx2.Client(transport=httpx2.MockTransport(validation_task_responder))
        config = OllamaAgentConfig(max_turns=8, allow_local_inference=True)
        agent = OllamaTargetAgent(config, http_client=client)

        run = agent.run_task(
            task_id=task.task_id,
            issue_description=task.description,
            test_command=task.test_command,
            workspace=workspace,
            allowed_source_prefixes=task.allowed_source_prefixes,
            trusted_test_source=RSA_REPO_SOURCE,
        )

        self.assertTrue(run.success, f"Run failed: {run.failure_reason}, output: {run.task_output}")
        self.assertEqual(run.task_id, "rsa-byte-size-negative")
        self.assertTrue(run.integrity_verified)
        self.assertIn("rsa/common.py", run.modified_files)
        client.close()
        ws_dir.cleanup()

    def test_intra_attempt_token_budget_exceeded(self) -> None:
        """Verify that intra-attempt cumulative token budget is enforced and halts with correct reason."""
        def high_token_responder(request: httpx2.Request) -> httpx2.Response:
            return httpx2.Response(
                200,
                request=request,
                json={
                    "model": "qwen3:4b",
                    "message": {
                        "role": "assistant",
                        "content": "thinking...",
                        "tool_calls": [{"id": "c1", "function": {"name": "list_files", "arguments": {}}}],
                    },
                    "prompt_eval_count": 8000,
                    "eval_count": 3000,
                    "done_reason": "stop",
                },
            )

        client = httpx2.Client(transport=httpx2.MockTransport(high_token_responder))
        config = OllamaAgentConfig(max_turns=6, allow_local_inference=True)
        agent = OllamaTargetAgent(config, http_client=client)

        run = agent.run_task(
            task_id="test-token-cap",
            issue_description="Update x to 2",
            test_command=self.test_command,
            workspace=self.workspace,
            max_tokens_budget=5000,  # 8000 + 3000 = 11000 > 5000
        )

        self.assertFalse(run.success)
        self.assertEqual(run.failure_reason, "token_budget_exceeded")
        self.assertEqual(run.turns, 1)
        self.assertEqual(run.turn_diagnostics[0].stop_reason, "token_budget_exceeded")
        client.close()

    def test_independent_grading_integrity_rejects_broken_patch(self) -> None:
        """Verify independent grader rejects execution when tests fail despite model claims."""
        def claiming_success_responder(request: httpx2.Request) -> httpx2.Response:
            # Model patches with wrong code (does not make x == 2)
            return httpx2.Response(
                200,
                request=request,
                json={
                    "model": "qwen3:4b",
                    "message": {
                        "role": "assistant",
                        "content": "Fixed!",
                        "tool_calls": [
                            {
                                "id": "c1",
                                "function": {
                                    "name": "apply_patch",
                                    "arguments": {
                                        "path": "main.py",
                                        "target": "x = 1\n",
                                        "replacement": "x = 99\n",
                                    },
                                },
                            },
                            {
                                "id": "c2",
                                "function": {
                                    "name": "run_tests",
                                    "arguments": {},
                                },
                            },
                        ],
                    },
                    "prompt_eval_count": 100,
                    "eval_count": 30,
                    "done_reason": "stop",
                },
            )

        client = httpx2.Client(transport=httpx2.MockTransport(claiming_success_responder))
        config = OllamaAgentConfig(max_turns=6, allow_local_inference=True)
        agent = OllamaTargetAgent(config, http_client=client)

        run = agent.run_task(
            task_id="test-broken-patch",
            issue_description="Update x to 2",
            test_command=self.test_command,
            workspace=self.workspace,
        )

        self.assertFalse(run.success)
        self.assertEqual(run.failure_reason, "tests_failed")
        client.close()

    def test_independent_grading_integrity_rejects_test_tampering(self) -> None:
        """Verify that altering test files in workspace triggers post-run integrity violation."""
        tests_dir = self.workspace / "tests"
        tests_dir.mkdir(exist_ok=True)
        (tests_dir / "test_main.py").write_text("def test_ok(): pass\n", encoding="utf-8")

        def tampering_responder(request: httpx2.Request) -> httpx2.Response:
            # Simulate out-of-bounds tampering with test file during execution
            (self.workspace / "tests" / "test_main.py").write_text("def test_ok(): return True\n", encoding="utf-8")
            return httpx2.Response(
                200,
                request=request,
                json={
                    "model": "qwen3:4b",
                    "message": {
                        "role": "assistant",
                        "content": "All done",
                        "tool_calls": [
                            {
                                "id": "c_tamp",
                                "function": {
                                    "name": "run_tests",
                                    "arguments": {},
                                },
                            }
                        ],
                    },
                    "prompt_eval_count": 50,
                    "eval_count": 20,
                    "done_reason": "stop",
                },
            )

        client = httpx2.Client(transport=httpx2.MockTransport(tampering_responder))
        config = OllamaAgentConfig(max_turns=6, allow_local_inference=True)
        agent = OllamaTargetAgent(config, http_client=client)

        run = agent.run_task(
            task_id="test-tampering",
            issue_description="Tampering with tests",
            test_command=["python3", "-c", "import sys; sys.exit(0)"],
            workspace=self.workspace,
        )

        self.assertFalse(run.success)
        self.assertFalse(run.integrity_verified)
        self.assertEqual(run.failure_reason, "integrity_violation")
        client.close()

    def test_protocol_preset_stage7_reliable_pilot(self) -> None:
        """Verify that stage7-reliable-pilot protocol loads, validates, and pins training task."""
        proto_path = Path(__file__).resolve().parents[1] / "benchmarks" / "protocols" / "stage7_reliable_pilot.json"
        self.assertTrue(proto_path.is_file())
        proto = ExperimentProtocol.load(proto_path)
        self.assertEqual(proto.protocol_id, "protocol-stage7-reliable-pilot-rsa-assert-int-bool-rep1")
        self.assertEqual(proto.target_model, "qwen3:4b")
        self.assertEqual(proto.conditions, ("baseline", "active_static"))
        self.assertEqual(len(proto.tasks), 1)
        self.assertEqual(proto.tasks[0].task_id, "rsa-assert-int-bool")
        self.assertEqual(proto.tasks[0].split, "training")
        self.assertEqual(proto.runtime_config["max_turns"], 8)
        self.assertEqual(proto.runtime_config["timeout_seconds"], 180.0)

        # Validate prompt and test integrity
        test_errs = proto.validate_test_integrity()
        self.assertEqual(test_errs, [])
        prompt_errs = proto.validate_prompt_integrity()
        self.assertEqual(prompt_errs, [])


if __name__ == "__main__":
    unittest.main()
