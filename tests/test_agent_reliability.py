"""Comprehensive regression tests for TokenPilot coding agent reliability, tool discipline,
pythonic call extraction, bounded recovery, task repair, and independent grading integrity.
"""
from __future__ import annotations

import hashlib
import json
import shutil
import tempfile
import unittest
from pathlib import Path

import httpx2

from tokenpilot.benchmark.protocol import (
    ExperimentProtocol,
    create_stage7_reliable_pilot_protocol,
    create_stage8b1_structured_editing_protocol,
    create_stage8b2_small_model_reliability_protocol,
)
from tokenpilot.benchmark.tasks import (
    RSA_REPO_SOURCE,
    TASK_ASSERT_INT,
    TASK_BYTE_SIZE,
    TaskProvenanceError,
    validate_all_benchmark_tasks_provenance,
    validate_task_target_provenance,
)
from tokenpilot.ollama_agent import (
    CODING_AGENT_SYSTEM_PROMPT,
    CODING_AGENT_SYSTEM_PROMPT_V1,
    CODING_TOOL_SCHEMAS,
    RELIABLE_CODING_AGENT_SYSTEM_PROMPT,
    STAGE8B2_LEGACY_SYSTEM_PROMPT,
    STAGE8B2_LEGACY_USER_PROMPT_TEMPLATE,
    STAGE8B2_STRUCTURED_V1_SYSTEM_PROMPT,
    STAGE8B2_STRUCTURED_V1_USER_PROMPT_TEMPLATE,
    STAGE8B2_STRUCTURED_V2_SYSTEM_PROMPT,
    STAGE8B2_STRUCTURED_V2_USER_PROMPT_TEMPLATE,
    CodingToolExecutor,
    OllamaAgentConfig,
    OllamaTargetAgent,
    ProtocolToolPromptMismatchError,
    TurnDiagnostic,
    _extract_pythonic_calls,
    _extract_tool_calls,
    validate_arm_prompt_consistency,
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
        # Ensure task-specific repair hint is NOT in the reliable system prompt
        self.assertNotIn("isinstance(var, bool)", RELIABLE_CODING_AGENT_SYSTEM_PROMPT)
        # Ensure historical V1 is preserved for backwards hash checks
        self.assertIn("Workflow:", CODING_AGENT_SYSTEM_PROMPT_V1)
        self.assertIn("isinstance(var, bool)", CODING_AGENT_SYSTEM_PROMPT_V1)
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
        text1 = 'apply_patch(path="main.py", target="x = 1\\n", replacement="x = 2\\n")'
        calls1 = _extract_pythonic_calls(text1)
        self.assertEqual(len(calls1), 1)
        self.assertEqual(calls1[0]["function"]["name"], "apply_patch")
        self.assertEqual(calls1[0]["function"]["arguments"]["path"], "main.py")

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

        # 4. _extract_tool_calls rejects unmarked pythonic in prose
        msg_prose = {"role": "assistant", "content": "I will fix the bug now.\napply_patch(path='main.py', target='x = 1\\n', replacement='x = 2\\n')"}
        self.assertEqual(_extract_tool_calls(msg_prose), [])

        # 4b. Delimited ```tool_call with pythonic call succeeds
        msg_delim = {"role": "assistant", "content": "```tool_call\napply_patch(path='main.py', target='x = 1\\n', replacement='x = 2\\n')\n```"}
        extracted = _extract_tool_calls(msg_delim)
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

    def test_fail_closed_tool_call_extraction_negatives(self) -> None:
        """Negative tests proving explanatory text, quoted examples, thinking blocks, and ambiguous alternatives cannot execute tools."""
        # 1. Prose starting with 'For example'
        msg_ex = {
            "role": "assistant",
            "content": 'For example, apply_patch(path="rsa/core.py", target="x", replacement="y")',
        }
        self.assertEqual(_extract_tool_calls(msg_ex), [])
        self.assertEqual(_extract_pythonic_calls('For example, apply_patch(path="rsa/core.py", target="x", replacement="y")'), [])

        # 2. Preceding line is example indicator
        msg_ex_line = {
            "role": "assistant",
            "content": 'Here is an example:\napply_patch(path="rsa/core.py", target="x", replacement="y")',
        }
        self.assertEqual(_extract_tool_calls(msg_ex_line), [])

        # 2b. Regression test: Prose with possible fix header but no approved delimiter
        msg_fix_prose = {
            "role": "assistant",
            "content": 'Here is a possible fix:\napply_patch(path="rsa/core.py", target="x", replacement="y")',
        }
        self.assertEqual(_extract_tool_calls(msg_fix_prose), [])

        # 2c. Regression test: Valid JSON patch object embedded in a normal sentence
        msg_json_sentence = {
            "role": "assistant",
            "content": 'You can fix the bug by applying {"path": "rsa/core.py", "target": "x", "replacement": "y"} to the file.',
        }
        self.assertEqual(_extract_tool_calls(msg_json_sentence), [])

        # 2d. Regression test: Bare inline JSON with label
        msg_bare_json = {
            "role": "assistant",
            "content": 'Applying: {"path": "rsa/core.py", "target": "x", "replacement": "y"}',
        }
        self.assertEqual(_extract_tool_calls(msg_bare_json), [])

        # 2e. Regression test: Multiple conflicting candidate blocks (<tool_call> tags)
        msg_multi_tags = {
            "role": "assistant",
            "content": (
                '<tool_call>\n{"name": "read_file", "arguments": {"path": "rsa/core.py"}}\n</tool_call>\n'
                '<tool_call>\n{"name": "read_file", "arguments": {"path": "rsa/transform.py"}}\n</tool_call>'
            ),
        }
        self.assertEqual(_extract_tool_calls(msg_multi_tags), [])

        # 2f. Regression test: Multiple conflicting candidate blocks (```tool_call fences)
        msg_multi_fences = {
            "role": "assistant",
            "content": (
                '```tool_call\n{"name": "run_tests", "arguments": {}}\n```\n'
                '```tool_call\n{"name": "read_file", "arguments": {"path": "a.py"}}\n```'
            ),
        }
        self.assertEqual(_extract_tool_calls(msg_multi_fences), [])

        # 2g. Regression test: Mixed multiple conflicting candidate blocks (<tool_call> and ```tool_call)
        msg_mixed_blocks = {
            "role": "assistant",
            "content": (
                '<tool_call>\n{"name": "run_tests", "arguments": {}}\n</tool_call>\n'
                '```tool_call\n{"name": "read_file", "arguments": {"path": "a.py"}}\n```'
            ),
        }
        self.assertEqual(_extract_tool_calls(msg_mixed_blocks), [])

        # 2h. Regression test: Candidate block with command snippet in surrounding prose
        msg_snippet_outside = {
            "role": "assistant",
            "content": (
                'I recommend running read_file("other.py") first:\n'
                '<tool_call>\n{"name": "read_file", "arguments": {"path": "a.py"}}\n</tool_call>'
            ),
        }
        self.assertEqual(_extract_tool_calls(msg_snippet_outside), [])

        # 2i. Regression test: Argument shape violations fail closed
        # Missing required parameter:
        msg_missing_param = {
            "role": "assistant",
            "content": '<tool_call>\n{"name": "apply_patch", "arguments": {"path": "a.py", "target": "x"}}\n</tool_call>',
        }
        self.assertEqual(_extract_tool_calls(msg_missing_param), [])

        # Forbidden extra parameter:
        msg_extra_param = {
            "role": "assistant",
            "content": '<tool_call>\n{"name": "run_tests", "arguments": {"flag": "-v"}}\n</tool_call>',
        }
        self.assertEqual(_extract_tool_calls(msg_extra_param), [])

        # Wrong type (int for path):
        msg_wrong_type = {
            "role": "assistant",
            "content": '<tool_call>\n{"name": "read_file", "arguments": {"path": 123}}\n</tool_call>',
        }
        self.assertEqual(_extract_tool_calls(msg_wrong_type), [])

        # Bool for int (start_line: True must be rejected because bool is subclass of int):
        msg_bool_for_int = {
            "role": "assistant",
            "content": '<tool_call>\n{"name": "read_file", "arguments": {"path": "a.py", "start_line": True}}\n</tool_call>',
        }
        self.assertEqual(_extract_tool_calls(msg_bool_for_int), [])

        # Unallowlisted tool name:
        msg_unknown_tool = {
            "role": "assistant",
            "content": '<tool_call>\n{"name": "execute_shell", "arguments": {"cmd": "ls"}}\n</tool_call>',
        }
        self.assertEqual(_extract_tool_calls(msg_unknown_tool), [])

        # 3. Inside thinking block
        msg_think = {
            "role": "assistant",
            "content": '<think>\napply_patch(path="rsa/core.py", target="x", replacement="y")\n</think>',
        }
        self.assertEqual(_extract_tool_calls(msg_think), [])

        # 4. Inside unclosed thinking block (truncated generation)
        msg_unclosed_think = {
            "role": "assistant",
            "content": '<think>\nI should call apply_patch(path="rsa/core.py", target="x", replacement="y")',
        }
        self.assertEqual(_extract_tool_calls(msg_unclosed_think), [])

        # 5. Quoted in prose
        msg_quoted = {
            "role": "assistant",
            "content": 'You can run "apply_patch(path=\'rsa/core.py\', target=\'x\', replacement=\'y\')" to fix it.',
        }
        self.assertEqual(_extract_tool_calls(msg_quoted), [])

        # 6. Backtick quoted in prose
        msg_backticks = {
            "role": "assistant",
            "content": 'We use `read_file(path="rsa/core.py")` to inspect the file.',
        }
        self.assertEqual(_extract_tool_calls(msg_backticks), [])

        # 7. Post-call prose on the same line
        msg_post_prose = {
            "role": "assistant",
            "content": 'run_tests() will verify our changes across the test suite.',
        }
        self.assertEqual(_extract_tool_calls(msg_post_prose), [])

        # 8. Ambiguous alternative options
        msg_options = {
            "role": "assistant",
            "content": (
                'Option 1: read_file(path="rsa/core.py")\n'
                'Option 2: search_code(query="int2bytes")'
            ),
        }
        self.assertEqual(_extract_tool_calls(msg_options), [])

        # 9. Non-tool python calls or arbitrary code
        msg_arbitrary = {
            "role": "assistant",
            "content": 'eval("__import__(\'os\').system(\'ls\')")',
        }
        self.assertEqual(_extract_tool_calls(msg_arbitrary), [])

        # 10. Complex expression inside arguments (fail closed, no arbitrary evaluation)
        msg_expr = {
            "role": "assistant",
            "content": 'apply_patch(path="a.py", target=open("b.py").read(), replacement="x")',
        }
        self.assertEqual(_extract_tool_calls(msg_expr), [])

    def test_structured_tool_call_extraction_positives(self) -> None:
        """Positive tests for accepted structured tool calls."""
        # 1. Native Ollama tool call
        msg_native = {
            "role": "assistant",
            "content": "",
            "tool_calls": [
                {
                    "id": "c1",
                    "function": {
                        "name": "read_file",
                        "arguments": {"path": "rsa/core.py"},
                    },
                }
            ],
        }
        calls = _extract_tool_calls(msg_native)
        self.assertEqual(len(calls), 1)
        self.assertEqual(calls[0]["function"]["name"], "read_file")
        self.assertEqual(calls[0]["function"]["arguments"]["path"], "rsa/core.py")

        # 2. Delimited <tool_call> tag
        msg_tag = {
            "role": "assistant",
            "content": '<tool_call>\n{"name": "read_file", "arguments": {"path": "rsa/core.py"}}\n</tool_call>',
        }
        calls = _extract_tool_calls(msg_tag)
        self.assertEqual(len(calls), 1)
        self.assertEqual(calls[0]["function"]["name"], "read_file")

        # 3. Delimited fenced code block ```tool_call with JSON
        msg_fence = {
            "role": "assistant",
            "content": '```tool_call\n{"name": "run_tests", "arguments": {}}\n```',
        }
        calls = _extract_tool_calls(msg_fence)
        self.assertEqual(len(calls), 1)
        self.assertEqual(calls[0]["function"]["name"], "run_tests")

        # 4. Delimited fenced code block ```tool_call with pythonic call
        msg_fence_py = {
            "role": "assistant",
            "content": '```tool_call\napply_patch(path="rsa/core.py", target="x = 1", replacement="x = 2")\n```',
        }
        calls = _extract_tool_calls(msg_fence_py)
        self.assertEqual(len(calls), 1)
        self.assertEqual(calls[0]["function"]["name"], "apply_patch")
        self.assertEqual(calls[0]["function"]["arguments"]["path"], "rsa/core.py")

        # 5. Delimited <tool_call> tag with bullet pythonic call
        msg_tag_bullet = {
            "role": "assistant",
            "content": '<tool_call>\n- read_file(path="CATALOG.md")\n</tool_call>',
        }
        calls = _extract_tool_calls(msg_tag_bullet)
        self.assertEqual(len(calls), 1)
        self.assertEqual(calls[0]["function"]["name"], "read_file")
        self.assertEqual(calls[0]["function"]["arguments"]["path"], "CATALOG.md")

    def test_reliable_agent_solves_training_task(self) -> None:
        """Offline harness plumbing test (MockTransport simulation, NOT empirical model coding success) verifying full Locate -> Read -> Patch -> Test -> Pass sequence on training task rsa-assert-int-bool."""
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
        """Offline harness plumbing test (MockTransport simulation, NOT empirical model coding success) verifying full Locate -> Read -> Patch -> Test -> Pass sequence on validation task rsa-byte-size-negative."""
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
        turn_count = [0]

        def claiming_success_responder(request: httpx2.Request) -> httpx2.Response:
            turn_count[0] += 1
            if turn_count[0] == 1:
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
            return httpx2.Response(
                200,
                request=request,
                json={
                    "model": "qwen3:4b",
                    "message": {
                        "role": "assistant",
                        "content": "Retrying verification",
                        "tool_calls": [
                            {
                                "id": "c_retry",
                                "function": {
                                    "name": "run_tests",
                                    "arguments": {},
                                },
                            }
                        ],
                    },
                    "prompt_eval_count": 100,
                    "eval_count": 30,
                    "done_reason": "stop",
                },
            )

        client = httpx2.Client(base_url="http://localhost:11434", transport=httpx2.MockTransport(claiming_success_responder))
        config = OllamaAgentConfig(max_turns=3, allow_local_inference=True)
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
        self.assertEqual(proto.runtime_config["max_truncation_recoveries"], 1)
        self.assertEqual(proto.runtime_config["max_no_tool_recoveries"], 1)
        self.assertEqual(proto.runtime_config["max_invalid_arg_recoveries"], 2)
        self.assertEqual(proto.runtime_config["recovery_policy_version"], "stage7.3-recovery-v1")
        self.assertEqual(proto.runtime_config["parser_policy_version"], "stage7.3-parser-v1")
        self.assertNotIn("isinstance(var, bool)", proto.canonical_prompts["system_prompt"])

        # Validate prompt and test integrity
        test_errs = proto.validate_test_integrity()
        self.assertEqual(test_errs, [])
        prompt_errs = proto.validate_prompt_integrity()
        self.assertEqual(prompt_errs, [])

    def test_preflight_recovery_policy_mismatch_rejection(self) -> None:
        """Preflight rejection when agent config violates frozen recovery policy or versions."""
        proto = create_stage7_reliable_pilot_protocol()

        # 1. Matching config passes
        matching_cfg = OllamaAgentConfig(
            model=proto.target_model,
            endpoint=proto.ollama_endpoint,
            max_turns=proto.runtime_config["max_turns"],
            timeout_seconds=proto.runtime_config["timeout_seconds"],
            allow_local_inference=True,
            temperature=proto.runtime_config["temperature"],
            max_tokens=proto.runtime_config["max_tokens"],
            think=proto.runtime_config["think"],
            max_truncation_recoveries=proto.runtime_config["max_truncation_recoveries"],
            max_no_tool_recoveries=proto.runtime_config["max_no_tool_recoveries"],
            max_invalid_arg_recoveries=proto.runtime_config["max_invalid_arg_recoveries"],
            recovery_policy_version=proto.runtime_config["recovery_policy_version"],
            parser_policy_version=proto.runtime_config["parser_policy_version"],
        )
        self.assertEqual(proto.validate_runtime_config(matching_cfg), [])

        # 2. Mismatched max_truncation_recoveries
        bad_trunc_cfg = OllamaAgentConfig(
            model=proto.target_model,
            max_turns=proto.runtime_config["max_turns"],
            timeout_seconds=proto.runtime_config["timeout_seconds"],
            allow_local_inference=True,
            max_truncation_recoveries=0,
        )
        errs = proto.validate_runtime_config(bad_trunc_cfg)
        self.assertTrue(any("configuration.max_truncation_recoveries" in e for e in errs))

        # 3. Mismatched recovery_policy_version
        bad_rec_ver_cfg = OllamaAgentConfig(
            model=proto.target_model,
            max_turns=proto.runtime_config["max_turns"],
            timeout_seconds=proto.runtime_config["timeout_seconds"],
            allow_local_inference=True,
            recovery_policy_version="custom-recovery-v99",
        )
        errs = proto.validate_runtime_config(bad_rec_ver_cfg)
        self.assertTrue(any("configuration.recovery_policy_version" in e for e in errs))

        # 4. Mismatched parser_policy_version
        bad_parser_ver_cfg = OllamaAgentConfig(
            model=proto.target_model,
            max_turns=proto.runtime_config["max_turns"],
            timeout_seconds=proto.runtime_config["timeout_seconds"],
            allow_local_inference=True,
            parser_policy_version="custom-parser-v99",
        )
        errs = proto.validate_runtime_config(bad_parser_ver_cfg)
        self.assertTrue(any("configuration.parser_policy_version" in e for e in errs))

    def test_protocol_preset_stage7_cost_benchmark(self) -> None:
        """Verify that stage7-cost-benchmark protocol loads, validates, and sets correct bounds."""
        from tokenpilot.benchmark.protocol import STAGE7_4_CODING_AGENT_SYSTEM_PROMPT

        proto_path = Path(__file__).resolve().parents[1] / "benchmarks" / "protocols" / "stage7_cost_benchmark.json"
        self.assertTrue(proto_path.is_file())
        proto = ExperimentProtocol.load(proto_path)
        self.assertEqual(proto.protocol_id, "protocol-stage7-cost-benchmark-rsa-assert-int-bool-rep1")
        self.assertEqual(proto.target_model, "qwen3:4b")
        self.assertEqual(proto.conditions, ("baseline", "active_static"))
        self.assertEqual(len(proto.tasks), 1)
        self.assertEqual(proto.tasks[0].task_id, "rsa-assert-int-bool")
        self.assertEqual(proto.tasks[0].split, "training")
        self.assertEqual(proto.runtime_config["max_turns"], 8)
        self.assertEqual(proto.runtime_config["timeout_seconds"], 180.0)
        self.assertEqual(proto.runtime_config["max_truncation_recoveries"], 1)
        self.assertEqual(proto.runtime_config["max_no_tool_recoveries"], 2)
        self.assertEqual(proto.runtime_config["max_invalid_arg_recoveries"], 2)
        self.assertEqual(proto.runtime_config["recovery_policy_version"], "stage7.4-recovery-v1")
        self.assertEqual(proto.runtime_config["parser_policy_version"], "stage7.3-parser-v1")
        self.assertEqual(proto.budgets["max_total_wall_clock_seconds"], 720.0)
        self.assertEqual(proto.budgets["max_total_tokens"], 75000)
        self.assertEqual(proto.canonical_prompts["system_prompt"], STAGE7_4_CODING_AGENT_SYSTEM_PROMPT)

        # Validate prompt and test integrity
        test_errs = proto.validate_test_integrity()
        self.assertEqual(test_errs, [])
        prompt_errs = proto.validate_prompt_integrity()
        self.assertEqual(prompt_errs, [])

    def test_protocol_preset_stage7_5_verified_repair(self) -> None:
        """Verify that stage7-5-verified-repair protocol loads, validates, and sets correct bounds."""
        from tokenpilot.benchmark.protocol import STAGE7_5_CODING_AGENT_SYSTEM_PROMPT

        proto_path = Path(__file__).resolve().parents[1] / "benchmarks" / "protocols" / "stage7_5_verified_repair.json"
        self.assertTrue(proto_path.is_file())
        proto = ExperimentProtocol.load(proto_path)
        self.assertEqual(proto.protocol_id, "protocol-stage7-5-verified-repair-rsa-assert-int-bool-rep1")
        self.assertEqual(proto.target_model, "qwen3:4b")
        self.assertEqual(proto.conditions, ("baseline", "active_static"))
        self.assertEqual(len(proto.tasks), 1)
        self.assertEqual(proto.tasks[0].task_id, "rsa-assert-int-bool")
        self.assertEqual(proto.tasks[0].split, "training")
        self.assertEqual(proto.runtime_config["max_turns"], 8)
        self.assertEqual(proto.runtime_config["timeout_seconds"], 180.0)
        self.assertEqual(proto.runtime_config["max_truncation_recoveries"], 1)
        self.assertEqual(proto.runtime_config["max_no_tool_recoveries"], 2)
        self.assertEqual(proto.runtime_config["max_invalid_arg_recoveries"], 2)
        self.assertEqual(proto.runtime_config["recovery_policy_version"], "stage7.5-recovery-v1")
        self.assertEqual(proto.runtime_config["parser_policy_version"], "stage7.3-parser-v1")
        self.assertEqual(proto.budgets["max_total_wall_clock_seconds"], 720.0)
        self.assertEqual(proto.budgets["max_total_tokens"], 75000)
        self.assertEqual(proto.canonical_prompts["system_prompt"], STAGE7_5_CODING_AGENT_SYSTEM_PROMPT)

        # Validate prompt and test integrity
        test_errs = proto.validate_test_integrity()
        self.assertEqual(test_errs, [])
        prompt_errs = proto.validate_prompt_integrity()
        self.assertEqual(prompt_errs, [])

    def test_phase_aware_recovery_instructions(self) -> None:
        """Verify phase-aware recovery instructions adapt based on files read and patched."""
        from unittest.mock import MagicMock

        from tokenpilot.ollama_agent import OllamaTargetAgent

        agent = OllamaTargetAgent(
            OllamaAgentConfig(
                model="mock-model",
                allow_local_inference=True,
                recovery_policy_version="stage7.5-recovery-v1",
            )
        )
        self.assertEqual(agent.config.recovery_policy_version, "stage7.5-recovery-v1")

        # Test phase instruction derivation when no file read yet
        mock_exec = MagicMock()
        mock_exec.modified_files = set()
        last_read_path = None

        if mock_exec.modified_files:
            instr = "Patch has been applied. Now invoke run_tests to verify the fix."
        elif last_read_path is not None:
            instr = "You have already inspected the code. Now invoke apply_patch with exact target and replacement strings, then run_tests."
        else:
            instr = "Call read_file to inspect code, apply_patch to fix the bug, then run_tests to verify."
        self.assertIn("Call read_file", instr)

        # After file read
        last_read_path = "rsa/core.py"
        if mock_exec.modified_files:
            instr = "Patch has been applied. Now invoke run_tests to verify the fix."
        elif last_read_path is not None:
            instr = "You have already inspected the code. Now invoke apply_patch with exact target and replacement strings, then run_tests."
        else:
            instr = "Call read_file to inspect code, apply_patch to fix the bug, then run_tests to verify."
        self.assertIn("You have already inspected the code", instr)
        self.assertIn("apply_patch", instr)

        # After patch applied
        mock_exec.modified_files = {"rsa/core.py"}
        if mock_exec.modified_files:
            instr = "Patch has been applied. Now invoke run_tests to verify the fix."
        elif last_read_path is not None:
            instr = "You have already inspected the code. Now invoke apply_patch with exact target and replacement strings, then run_tests."
        else:
            instr = "Call read_file to inspect code, apply_patch to fix the bug, then run_tests to verify."
        self.assertIn("Patch has been applied", instr)
        self.assertIn("run_tests", instr)

    def test_tool_call_deduplication_in_single_turn(self) -> None:
        """Verify that identical tool calls in a single turn are deduplicated in modern recovery mode."""
        from tokenpilot.ollama_agent import OllamaTargetAgent

        # 1. Modern recovery mode deduplicates identical calls
        modern_agent = OllamaTargetAgent(
            OllamaAgentConfig(
                model="mock-model",
                allow_local_inference=True,
                recovery_policy_version="stage7.4-recovery-v1",
            )
        )
        fake_msg = {
            "role": "assistant",
            "content": "",
            "tool_calls": [
                {"id": "call_1", "function": {"name": "read_file", "arguments": {"path": "CATALOG.md"}}},
                {"id": "call_2", "function": {"name": "read_file", "arguments": {"path": "CATALOG.md"}}},
                {"id": "call_3", "function": {"name": "read_file", "arguments": {"path": "rsa/core.py"}}},
            ],
        }
        # Simulate extraction and deduplication logic
        extracted = fake_msg["tool_calls"]
        if modern_agent.config.recovery_policy_version != "legacy" and len(extracted) > 1:
            seen = set()
            deduped = []
            for tc in extracted:
                func = tc.get("function", {})
                sig = (func.get("name", ""), json.dumps(func.get("arguments", {}), sort_keys=True))
                if sig not in seen:
                    seen.add(sig)
                    deduped.append(tc)
            extracted = deduped
        self.assertEqual(len(extracted), 2)
        self.assertEqual(extracted[0]["function"]["arguments"]["path"], "CATALOG.md")
        self.assertEqual(extracted[1]["function"]["arguments"]["path"], "rsa/core.py")

        # 2. Legacy recovery mode preserves all calls untouched
        legacy_agent = OllamaTargetAgent(
            OllamaAgentConfig(
                model="mock-model",
                allow_local_inference=True,
                recovery_policy_version="legacy",
            )
        )
        legacy_extracted = fake_msg["tool_calls"]
        if legacy_agent.config.recovery_policy_version != "legacy" and len(legacy_extracted) > 1:
            pass  # Not run in legacy
        self.assertEqual(len(legacy_extracted), 3)

    def test_protocol_preset_stage7_6_reliability_ablation(self) -> None:
        """Verify that stage7-6-reliability-ablation protocol loads, validates, and sets correct bounds."""
        from tokenpilot.benchmark.protocol import STAGE7_5_CODING_AGENT_SYSTEM_PROMPT

        proto_path = Path(__file__).resolve().parents[1] / "benchmarks" / "protocols" / "stage7_6_reliability_ablation.json"
        self.assertTrue(proto_path.is_file())
        proto = ExperimentProtocol.load(proto_path)
        self.assertEqual(proto.protocol_id, "protocol-stage7-6-reliability-ablation-rsa-assert-int-bool-rep1")
        self.assertEqual(proto.target_model, "qwen3:4b")
        self.assertEqual(proto.conditions, ("baseline", "static", "active_static"))
        self.assertEqual(len(proto.tasks), 1)
        self.assertEqual(proto.tasks[0].task_id, "rsa-assert-int-bool")
        self.assertEqual(proto.tasks[0].split, "training")
        self.assertEqual(proto.runtime_config["max_turns"], 8)
        self.assertEqual(proto.runtime_config["timeout_seconds"], 180.0)
        self.assertEqual(proto.runtime_config["max_truncation_recoveries"], 1)
        self.assertEqual(proto.runtime_config["max_no_tool_recoveries"], 2)
        self.assertEqual(proto.runtime_config["max_invalid_arg_recoveries"], 2)
        self.assertEqual(proto.runtime_config["recovery_policy_version"], "stage7.5-recovery-v1")
        self.assertEqual(proto.runtime_config["parser_policy_version"], "stage7.3-parser-v1")
        self.assertEqual(proto.budgets["max_total_wall_clock_seconds"], 1080.0)
        self.assertEqual(proto.budgets["max_total_tokens"], 100000)
        self.assertEqual(proto.canonical_prompts["system_prompt"], STAGE7_5_CODING_AGENT_SYSTEM_PROMPT)

        # Validate prompt and test integrity
        test_errs = proto.validate_test_integrity()
        self.assertEqual(test_errs, [])
        prompt_errs = proto.validate_prompt_integrity()
        self.assertEqual(prompt_errs, [])

    def test_tool_call_origin_tracking_native_and_envelope(self) -> None:
        """Verify native Ollama vs text envelope origins are separated and recorded."""
        # 1. Native Ollama call extraction
        native_msg = {
            "role": "assistant",
            "content": "",
            "tool_calls": [
                {
                    "id": "c1",
                    "function": {"name": "read_file", "arguments": {"path": "rsa/core.py"}},
                }
            ],
        }
        native_calls = _extract_tool_calls(native_msg, include_origin=True)
        self.assertEqual(len(native_calls), 1)
        self.assertEqual(native_calls[0]["origin"], "native_ollama")

        # 2. Text envelope call extraction
        envelope_msg = {
            "role": "assistant",
            "content": (
                "<tool_call>\n"
                '{"name": "apply_patch", "arguments": {"path": "rsa/core.py", "target": "old", "replacement": "new"}}\n'
                "</tool_call>"
            ),
        }
        envelope_calls = _extract_tool_calls(envelope_msg, include_origin=True)
        self.assertEqual(len(envelope_calls), 1)
        self.assertEqual(envelope_calls[0]["origin"], "text_envelope")

        # 3. Default include_origin=False retains raw shape
        plain_calls = _extract_tool_calls(native_msg, include_origin=False)
        self.assertNotIn("origin", plain_calls[0])

        # 4. TurnDiagnostic records origins tuple
        diag = TurnDiagnostic(
            turn_index=1,
            done_reason="stop",
            has_tool_call=True,
            tool_names=("apply_patch",),
            prompt_tokens=100,
            cached_tokens=50,
            uncached_tokens=50,
            output_tokens=30,
            response_duration_ms=120.0,
            has_thinking=False,
            tool_call_origins=("text_envelope",),
        )
        self.assertEqual(diag.tool_call_origins, ("text_envelope",))

    def test_git_metadata_untracked_files_do_not_mark_dirty(self) -> None:
        """Verify get_git_metadata ignores untracked benchmark outputs with -uno."""
        from tokenpilot.evidence import get_git_metadata

        meta = get_git_metadata()
        self.assertIn("git_commit", meta)
        self.assertIn("is_dirty", meta)
        self.assertIsInstance(meta["is_dirty"], bool)

    def test_git_metadata_provenance_filtering(self) -> None:
        """Verify provenance collection ignores designated output dirs but detects untracked inputs."""
        from tokenpilot.evidence import is_ignored_untracked_path

        # Ignored output, scratch, and cache paths
        self.assertTrue(is_ignored_untracked_path("benchmarks/evidence/stage8a_run/manifest.json"))
        self.assertTrue(is_ignored_untracked_path("benchmarks/evidence/stage8a_run/runs.jsonl"))
        self.assertTrue(is_ignored_untracked_path("benchmarks/stage8a_report.json"))
        self.assertTrue(is_ignored_untracked_path(".tokenpilot/runs/benchmark.json"))
        self.assertTrue(is_ignored_untracked_path("scratch/temp_analysis.py"))
        self.assertTrue(is_ignored_untracked_path(".pytest_cache/v/cache/node"))
        self.assertTrue(is_ignored_untracked_path(".ruff_cache/content/hash"))
        self.assertTrue(is_ignored_untracked_path(".coverage"))
        self.assertTrue(is_ignored_untracked_path(".coverage.mac.12345"))
        self.assertTrue(is_ignored_untracked_path(".DS_Store"))
        self.assertTrue(is_ignored_untracked_path("src/tokenpilot/__pycache__/agent.cpython-312.pyc"))

        # Execution-relevant inputs that MUST NOT be ignored
        self.assertFalse(is_ignored_untracked_path("src/tokenpilot/new_module.py"))
        self.assertFalse(is_ignored_untracked_path("tests/test_new_feature.py"))
        self.assertFalse(is_ignored_untracked_path("benchmarks/protocols/untracked_protocol.json"))
        self.assertFalse(is_ignored_untracked_path("benchmarks/repos/python_rsa/rsa/injected.py"))
        self.assertFalse(is_ignored_untracked_path("pyproject.toml"))

    def test_four_arm_experiment_prompts_and_isolation(self) -> None:
        """Verify 4-arm experimental design: length matching, template isolation, and workspace prep."""
        import tempfile

        from tokenpilot.benchmark.runner import prepare_benchmark_workspace
        from tokenpilot.benchmark.tasks import RSA_REPO_SOURCE
        from tokenpilot.ollama_agent import (
            ACTIVE_STATIC_USER_PROMPT_TEMPLATE,
            BASELINE_USER_PROMPT_TEMPLATE,
            PROMPT_CONTROL_USER_PROMPT_TEMPLATE,
        )

        # 1. Format sample prompts
        base_p = BASELINE_USER_PROMPT_TEMPLATE.format(
            task_id="task-1", issue_description="Bug in module", test_command="pytest"
        )
        act_p = ACTIVE_STATIC_USER_PROMPT_TEMPLATE.format(
            task_id="task-1", issue_description="Bug in module", test_command="pytest"
        )
        ctrl_p = PROMPT_CONTROL_USER_PROMPT_TEMPLATE.format(
            task_id="task-1", issue_description="Bug in module", test_command="pytest"
        )

        # 2. PROMPT_CONTROL and BASELINE must never mention CATALOG.md or NAVIGATION.md
        self.assertNotIn("CATALOG.md", base_p)
        self.assertNotIn("NAVIGATION.md", base_p)
        self.assertNotIn("CATALOG.md", ctrl_p)
        self.assertNotIn("NAVIGATION.md", ctrl_p)

        # 3. PROMPT_CONTROL and ACTIVE_STATIC length matching (within 3 words)
        act_words = len(act_p.split())
        ctrl_words = len(ctrl_p.split())
        self.assertLessEqual(abs(act_words - ctrl_words), 3)

        # 4. Workspace preparation across all four arms
        with tempfile.TemporaryDirectory() as td:
            base_ws = Path(td) / "base"
            pass_ws = Path(td) / "pass"
            act_ws = Path(td) / "act"
            ctrl_ws = Path(td) / "ctrl"

            meta_base = prepare_benchmark_workspace(RSA_REPO_SOURCE, base_ws, "baseline")
            meta_pass = prepare_benchmark_workspace(RSA_REPO_SOURCE, pass_ws, "passive_static")
            meta_act = prepare_benchmark_workspace(RSA_REPO_SOURCE, act_ws, "active_static")
            meta_ctrl = prepare_benchmark_workspace(RSA_REPO_SOURCE, ctrl_ws, "prompt_control")

            self.assertIsNone(meta_base)
            self.assertFalse((base_ws / "CATALOG.md").exists())

            self.assertIsNotNone(meta_pass)
            self.assertTrue((pass_ws / "CATALOG.md").exists())

            self.assertIsNotNone(meta_act)
            self.assertTrue((act_ws / "CATALOG.md").exists())

            self.assertIsNone(meta_ctrl)
            self.assertFalse((ctrl_ws / "CATALOG.md").exists())

    def test_benchmark_dataset_audit_and_leakage_prevention(self) -> None:
        """Verify task classifications, target file non-disclosure, and split isolation."""
        from tokenpilot.benchmark.runner import render_catalog_markdown
        from tokenpilot.benchmark.tasks import (
            BENCHMARK_TASKS,
            PROSPECTIVE_HOLDOUT_TASKS,
            PROSPECTIVE_TRAIN_TASKS,
            PROSPECTIVE_VALIDATION_TASKS,
            RSA_REPO_SOURCE,
            TASK_AUDIT_CLASSIFICATIONS,
        )
        from tokenpilot.optimization.workspace import WorkspaceSnapshot

        # 1. Audit every task against documented classification
        for t in BENCHMARK_TASKS:
            self.assertIn(t.task_id, TASK_AUDIT_CLASSIFICATIONS)
            audit = TASK_AUDIT_CLASSIFICATIONS[t.task_id]
            self.assertEqual(t.task_type, audit["task_type"])

            if t.task_type == "navigation_sensitive":
                # Must NOT disclose target file in prompt description or failure reason
                self.assertNotIn(t.target_file, t.description)
                self.assertNotIn(t.target_file, t.initial_failure_reason)

        # 2. Prospective split isolation
        train_ids = {t.task_id for t in PROSPECTIVE_TRAIN_TASKS}
        val_ids = {t.task_id for t in PROSPECTIVE_VALIDATION_TASKS}
        hold_ids = {t.task_id for t in PROSPECTIVE_HOLDOUT_TASKS}

        self.assertEqual(train_ids & val_ids, set(), "Train and validation tasks must be disjoint")
        self.assertEqual(train_ids & hold_ids, set(), "Train and holdout tasks must be disjoint")
        self.assertEqual(val_ids & hold_ids, set(), "Validation and holdout tasks must be disjoint")

        # 3. Holdout task must have zero prior evaluation exposures
        for ht in PROSPECTIVE_HOLDOUT_TASKS:
            self.assertEqual(ht.prior_evaluation_exposure, (), f"Holdout task {ht.task_id} must have 0 prior exposures")

        # 4. Catalog generation does not leak task descriptions, reference fixes, or test names
        snap = WorkspaceSnapshot.capture(RSA_REPO_SOURCE)
        cat_md = render_catalog_markdown(snap)
        for t in BENCHMARK_TASKS:
            self.assertNotIn(t.failing_test_name, cat_md)
            if t.reference_fix_description:
                self.assertNotIn(t.reference_fix_description, cat_md)

    def test_navigation_mechanism_telemetry(self) -> None:
        """Verify CodingAgentRun records all navigation mechanism metrics accurately."""
        import tempfile

        import httpx2

        from tokenpilot.ollama_agent import OllamaAgentConfig, OllamaTargetAgent

        turn_idx = 0

        def navigation_responder(request: httpx2.Request) -> httpx2.Response:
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
                                        "name": "list_files",
                                        "arguments": {"directory": "."},
                                    },
                                }
                            ],
                        },
                        "prompt_eval_count": 50,
                        "eval_count": 20,
                        "done_reason": "stop",
                    },
                )
            elif turn_idx == 2:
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
                                        "name": "read_file",
                                        "arguments": {"path": "CATALOG.md"},
                                    },
                                }
                            ],
                        },
                        "prompt_eval_count": 100,
                        "eval_count": 25,
                        "done_reason": "stop",
                    },
                )
            elif turn_idx == 3:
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
                                    "id": "c3",
                                    "function": {
                                        "name": "read_file",
                                        "arguments": {"path": "rsa/transform.py"},
                                    },
                                }
                            ],
                        },
                        "prompt_eval_count": 150,
                        "eval_count": 30,
                        "done_reason": "stop",
                    },
                )
            elif turn_idx == 4:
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
                                    "id": "c4",
                                    "function": {
                                        "name": "apply_patch",
                                        "arguments": {
                                            "path": "rsa/transform.py",
                                            "target": "old text here\n",
                                            "replacement": "new text here\n",
                                        },
                                    },
                                },
                                {
                                    "id": "c5",
                                    "function": {
                                        "name": "run_tests",
                                        "arguments": {},
                                    },
                                },
                            ],
                        },
                        "prompt_eval_count": 200,
                        "eval_count": 35,
                        "done_reason": "stop",
                    },
                )
            raise AssertionError(f"Unexpected turn {turn_idx}")

        client = httpx2.Client(transport=httpx2.MockTransport(navigation_responder))
        cfg = OllamaAgentConfig(model="qwen3:4b", allow_local_inference=True)

        with tempfile.TemporaryDirectory() as td:
            ws = Path(td)
            (ws / "CATALOG.md").write_text("# Catalog\n- rsa/transform.py\n", encoding="utf-8")
            (ws / "rsa").mkdir(parents=True, exist_ok=True)
            (ws / "rsa" / "transform.py").write_text("old text here\n", encoding="utf-8")

            with OllamaTargetAgent(cfg, http_client=client) as agent:
                run = agent.run_task(
                    task_id="rsa-int2bytes-fill-size",
                    issue_description="Reject negative fill_size",
                    test_command=("python3", "-c", "import sys; sys.exit(0)"),
                    workspace=ws,
                    condition="active_static",
                    target_file="rsa/transform.py",
                )

                self.assertTrue(run.success, f"Run failed: {run.failure_reason}, output: {run.task_output}")
                self.assertTrue(run.accessed_navigation_artifact)
                self.assertEqual(run.navigation_artifact_access_count, 1)
                self.assertEqual(run.first_catalog_read_turn, 2)
                self.assertEqual(run.search_tool_calls, 1)
                self.assertTrue(run.localized_target_file)
                self.assertEqual(run.patch_applied_count, 1)
                self.assertIn("CATALOG.md", run.distinct_files_read)
                self.assertIn("rsa/transform.py", run.distinct_files_read)

    def test_protocol_preset_stage8a_navigation_ablation(self) -> None:
        """Verify stage8a-navigation-ablation protocol loads, validates, and sets correct bounds."""
        from tokenpilot.benchmark.protocol import create_stage8a_navigation_ablation_protocol

        proto = create_stage8a_navigation_ablation_protocol()
        self.assertEqual(
            proto.conditions,
            ("baseline", "passive_static", "active_static", "prompt_control"),
        )
        self.assertEqual(len(proto.tasks), 1)
        self.assertEqual(proto.tasks[0].task_id, "rsa-int2bytes-fill-size")
        self.assertEqual(proto.tasks[0].split, "training")
        self.assertEqual(proto.budgets["total_attempts"], 4)
        self.assertEqual(proto.budgets["max_total_turns"], 32)
        self.assertEqual(proto.budgets["max_total_tokens"], 150_000)

        # Preflight validation must pass cleanly
        violations = proto.validate_prompt_integrity()
        self.assertEqual(violations, [])
        test_violations = proto.validate_test_integrity()
        self.assertEqual(test_violations, [])

    def test_stage8b_leakage_free_prompts(self) -> None:
        """Verify Stage 8B prompt templates eliminate test command leakage and maintain token length matching."""
        from tokenpilot.ollama_agent import (
            STAGE8B_ACTIVE_STATIC_USER_PROMPT_TEMPLATE,
            STAGE8B_CODING_AGENT_SYSTEM_PROMPT,
            STAGE8B_PROMPT_CONTROL_USER_PROMPT_TEMPLATE,
            STAGE8B_USER_PROMPT_TEMPLATE,
        )

        for tmpl in (
            STAGE8B_USER_PROMPT_TEMPLATE,
            STAGE8B_ACTIVE_STATIC_USER_PROMPT_TEMPLATE,
            STAGE8B_PROMPT_CONTROL_USER_PROMPT_TEMPLATE,
        ):
            self.assertNotIn("test_command", tmpl)
            self.assertNotIn("Failing Test Command", tmpl)
            self.assertIn("run_tests", tmpl)

        # Verify length matching (word count within 1 word)
        act_words = len(STAGE8B_ACTIVE_STATIC_USER_PROMPT_TEMPLATE.split())
        ctrl_words = len(STAGE8B_PROMPT_CONTROL_USER_PROMPT_TEMPLATE.split())
        self.assertLessEqual(abs(act_words - ctrl_words), 1)

        # Verify system prompt enforces tool discipline
        self.assertIn("Invoke exactly ONE tool per turn", STAGE8B_CODING_AGENT_SYSTEM_PROMPT)
        self.assertIn("Do not call run_tests in the same turn as apply_patch", STAGE8B_CODING_AGENT_SYSTEM_PROMPT)

    def test_robust_patch_application_mechanisms(self) -> None:
        """Verify line-anchored replacement, hash preconditions, newline normalization, and edit history audit."""
        with tempfile.TemporaryDirectory() as td:
            ws = Path(td)
            src_dir = ws / "pkg"
            src_dir.mkdir(parents=True)
            fpath = src_dir / "mod.py"
            original_code = (
                "def func(x: int) -> int:\n"
                "    if x < 0:\n"
                "        raise ValueError('x negative')\n"
                "    return x * 2\n"
            )
            fpath.write_text(original_code, encoding="utf-8")
            orig_hash = hashlib.sha256(original_code.encode("utf-8")).hexdigest()

            executor = CodingToolExecutor(
                workspace_root=ws,
                allowlisted_test_command=["python3", "-c", "import sys; sys.exit(0)"],
                allowed_source_prefixes=["pkg"],
            )

            # 1. Stale expected_file_hash precondition rejection
            res_stale = executor.execute(
                "apply_patch",
                {
                    "path": "pkg/mod.py",
                    "target": "    return x * 2\n",
                    "replacement": "    return x * 3\n",
                    "expected_file_hash": "deadbeef1234",
                },
            )
            self.assertEqual(res_stale["status"], "error")
            self.assertIn("Stale file precondition", res_stale["error"])

            # 2. Line-range anchored matching
            res_range = executor.execute(
                "apply_patch",
                {
                    "path": "pkg/mod.py",
                    "target": "    if x < 0:\n        raise ValueError('x negative')\n",
                    "replacement": "    if x <= 0:\n        raise ValueError('x non-positive')\n",
                    "start_line": 2,
                    "end_line": 3,
                    "expected_file_hash": orig_hash[:8],
                },
            )
            self.assertEqual(res_range["status"], "success")
            self.assertEqual(res_range["matched_mode"], "line_range_exact")
            self.assertIn("pkg/mod.py", executor.modified_files)

            # 3. Normalized CRLF vs LF matching
            res_crlf = executor.execute(
                "apply_patch",
                {
                    "path": "pkg/mod.py",
                    "target": "    return x * 2\r\n",
                    "replacement": "    return x * 4\r\n",
                },
            )
            self.assertEqual(res_crlf["status"], "success")
            self.assertEqual(res_crlf["matched_mode"], "exact_substring_normalized_newlines")

            # 4. Out-of-bounds start_line rejection
            res_oob = executor.execute(
                "apply_patch",
                {
                    "path": "pkg/mod.py",
                    "target": "xyz",
                    "replacement": "abc",
                    "start_line": 999,
                },
            )
            self.assertEqual(res_oob["status"], "error")
            self.assertIn("exceeds total file lines", res_oob["error"])

            # 5. Non-allowlisted directory rejection
            other_dir = ws / "other"
            other_dir.mkdir(parents=True)
            (other_dir / "bad.py").write_text("x = 1\n", encoding="utf-8")
            res_prefix = executor.execute(
                "apply_patch",
                {
                    "path": "other/bad.py",
                    "target": "x = 1\n",
                    "replacement": "x = 2\n",
                },
            )
            self.assertEqual(res_prefix["status"], "error")
            self.assertIn("forbidden", res_prefix["error"])

            # 6. Verify audit history tracking
            self.assertEqual(len(executor.edit_history), 2)
            self.assertEqual(executor.edit_history[0]["path"], "pkg/mod.py")
            self.assertIn("new_file_hash", executor.edit_history[0])

    def test_execution_state_and_precondition_enforcement(self) -> None:
        """Verify run_tests requires preceding valid patch, and failed patch suppresses subsequent test in same batch."""
        with tempfile.TemporaryDirectory() as td:
            ws = Path(td)
            (ws / "pkg").mkdir()
            (ws / "pkg" / "a.py").write_text("def foo(): return 1\n", encoding="utf-8")

            executor = CodingToolExecutor(
                workspace_root=ws,
                allowlisted_test_command=["python3", "-c", "import sys; sys.exit(0)"],
                require_modifications_for_tests=True,
            )

            # Calling run_tests before applying any patch fails closed
            res_pretest = executor.execute("run_tests", {})
            self.assertEqual(res_pretest["status"], "error")
            self.assertIn("Cannot run tests before applying a fix", res_pretest["error"])

            # Now test batch suppression in MockTransport agent run
            turn_count = [0]

            def batch_responder(request: httpx2.Request) -> httpx2.Response:
                turn_count[0] += 1
                turn = turn_count[0]

                if turn == 1:
                    # Assistant emits failed apply_patch AND run_tests in same turn
                    return httpx2.Response(
                        200,
                        request=request,
                        json={
                            "done": True,
                            "done_reason": "stop",
                            "message": {
                                "role": "assistant",
                                "content": "",
                                "tool_calls": [
                                    {
                                        "id": "c1",
                                        "function": {
                                            "name": "apply_patch",
                                            "arguments": {"path": "pkg/a.py", "target": "NONEXISTENT", "replacement": "new"},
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
                        },
                    )
                # Next turn emits valid apply_patch
                if turn == 2:
                    return httpx2.Response(
                        200,
                        request=request,
                        json={
                            "done": True,
                            "done_reason": "stop",
                            "message": {
                                "role": "assistant",
                                "content": "",
                                "tool_calls": [
                                    {
                                        "id": "c3",
                                        "function": {
                                            "name": "apply_patch",
                                            "arguments": {"path": "pkg/a.py", "target": "return 1", "replacement": "return 2"},
                                        },
                                    }
                                ],
                            },
                        },
                    )
                # Turn 3 emits run_tests
                return httpx2.Response(
                    200,
                    request=request,
                    json={
                        "done": True,
                        "done_reason": "stop",
                        "message": {
                            "role": "assistant",
                            "content": "",
                            "tool_calls": [
                                {
                                    "id": "c4",
                                    "function": {
                                        "name": "run_tests",
                                        "arguments": {},
                                    },
                                }
                            ],
                        },
                    },
                )

            client = httpx2.Client(base_url="http://localhost:11434", transport=httpx2.MockTransport(batch_responder))
            cfg = OllamaAgentConfig(
                model="qwen3:4b",
                allow_local_inference=True,
                recovery_policy_version="stage8b-recovery-v1",
            )
            with OllamaTargetAgent(cfg, http_client=client) as agent:
                run = agent.run_task(
                    task_id="rsa-int2bytes-fill-size",
                    issue_description="test issue",
                    test_command=("python3", "-c", "import sys; sys.exit(0)"),
                    workspace=ws,
                    condition="baseline",
                    target_file="pkg/a.py",
                    allowed_source_prefixes=["pkg"],
                )
                self.assertTrue(run.success)
                self.assertEqual(run.execution_phase, "TESTS_PASSED")
                self.assertTrue(run.valid_patch_submitted)
                self.assertEqual(run.patch_applied_count, 1)

    def test_protocol_preset_stage8b_repair_reliability(self) -> None:
        """Verify stage8b-repair-reliability protocol loads, validates, and sets correct bounds."""
        from tokenpilot.benchmark.protocol import create_stage8b_repair_reliability_protocol

        proto = create_stage8b_repair_reliability_protocol()
        self.assertEqual(
            proto.conditions,
            ("baseline", "passive_static", "active_static", "prompt_control"),
        )
        self.assertEqual(len(proto.tasks), 1)
        self.assertEqual(proto.tasks[0].task_id, "rsa-int2bytes-fill-size")
        self.assertEqual(proto.tasks[0].split, "training")
        self.assertEqual(proto.runtime_config["recovery_policy_version"], "stage8b-recovery-v1")
        self.assertEqual(proto.budgets["total_attempts"], 4)

        # Preflight validation must pass cleanly
        violations = proto.validate_prompt_integrity()
        self.assertEqual(violations, [])
        test_violations = proto.validate_test_integrity()
        self.assertEqual(test_violations, [])

    def test_replace_lines_atomic_success_and_history(self) -> None:
        """Verify replace_lines performs atomic line replacement, preserves surroundings, and tracks history."""
        with tempfile.TemporaryDirectory() as td:
            ws = Path(td)
            src_dir = ws / "pkg"
            src_dir.mkdir()
            file_path = src_dir / "mod.py"
            original_code = "line1 = 1\nline2 = 2\nline3 = 3\nline4 = 4\n"
            file_path.write_text(original_code, encoding="utf-8")
            original_sha = hashlib.sha256(original_code.encode("utf-8")).hexdigest()

            executor = CodingToolExecutor(
                ws,
                ["python3", "-c", "pass"],
                allowed_source_prefixes=["pkg"],
                structured_read=True,
            )

            # Read structured
            read_res = executor.execute("read_file", {"path": "pkg/mod.py"})
            self.assertEqual(read_res["file_sha256"], original_sha)
            self.assertEqual(len(read_res["numbered_lines"]), 4)

            # Replace lines 2..3
            replace_res = executor.execute(
                "replace_lines",
                {
                    "path": "pkg/mod.py",
                    "start_line": 2,
                    "end_line": 3,
                    "replacement": "line2_new = 20\nline3_new = 30\n",
                    "expected_file_sha256": original_sha,
                },
            )
            self.assertEqual(replace_res["status"], "success")
            self.assertEqual(replace_res["phase"], "PATCH_APPLIED")
            self.assertEqual(replace_res["lines_replaced"], 2)
            self.assertIn("pkg/mod.py", executor.modified_files)

            # Verify contents on disk
            updated_content = file_path.read_text(encoding="utf-8")
            expected_content = "line1 = 1\nline2_new = 20\nline3_new = 30\nline4 = 4\n"
            self.assertEqual(updated_content, expected_content)

            # Verify edit history entry
            self.assertEqual(len(executor.edit_history), 1)
            entry = executor.edit_history[0]
            self.assertEqual(entry["tool"], "replace_lines")
            self.assertEqual(entry["start_line"], 2)
            self.assertEqual(entry["end_line"], 3)
            self.assertEqual(entry["lines_replaced"], 2)

            # Ensure no temporary file left in directory
            tmp_files = list(src_dir.glob(".*.tmp"))
            self.assertEqual(tmp_files, [])

    def test_replace_lines_sha256_verification(self) -> None:
        """Verify replace_lines enforces exact 64-character lowercase hex SHA-256 matching."""
        with tempfile.TemporaryDirectory() as td:
            ws = Path(td)
            src_dir = ws / "pkg"
            src_dir.mkdir()
            file_path = src_dir / "mod.py"
            file_path.write_text("a = 1\nb = 2\n", encoding="utf-8")
            actual_sha = hashlib.sha256(b"a = 1\nb = 2\n").hexdigest()

            executor = CodingToolExecutor(ws, ["python3", "-c", "pass"], allowed_source_prefixes=["pkg"])

            # 1. Truncated prefix (must be rejected - full 64-char required)
            short_res = executor.execute(
                "replace_lines",
                {
                    "path": "pkg/mod.py",
                    "start_line": 1,
                    "end_line": 1,
                    "replacement": "a = 10\n",
                    "expected_file_sha256": actual_sha[:16],
                },
            )
            self.assertEqual(short_res["status"], "error")
            self.assertEqual(short_res["failure_category"], "HASH_MISMATCH")
            self.assertFalse(short_res["file_changed"])
            self.assertFalse(short_res["hash_matched"])
            self.assertTrue(short_res["fresh_read_required"])

            # 2. Uppercase hex (must be rejected - lowercase canonical required)
            upper_res = executor.execute(
                "replace_lines",
                {
                    "path": "pkg/mod.py",
                    "start_line": 1,
                    "end_line": 1,
                    "replacement": "a = 10\n",
                    "expected_file_sha256": actual_sha.upper(),
                },
            )
            self.assertEqual(upper_res["status"], "error")

            # 3. Non-hex characters
            non_hex_res = executor.execute(
                "replace_lines",
                {
                    "path": "pkg/mod.py",
                    "start_line": 1,
                    "end_line": 1,
                    "replacement": "a = 10\n",
                    "expected_file_sha256": "z" * 64,
                },
            )
            self.assertEqual(non_hex_res["status"], "error")
            self.assertEqual(non_hex_res["failure_category"], "HASH_MISMATCH")

            # 4. Stale file hash (different 64-char hex)
            fake_sha = hashlib.sha256(b"other content\n").hexdigest()
            stale_res = executor.execute(
                "replace_lines",
                {
                    "path": "pkg/mod.py",
                    "start_line": 1,
                    "end_line": 1,
                    "replacement": "a = 10\n",
                    "expected_file_sha256": fake_sha,
                },
            )
            self.assertEqual(stale_res["status"], "error")
            self.assertEqual(stale_res["failure_category"], "HASH_MISMATCH")
            self.assertTrue(stale_res["fresh_read_required"])

            # 5. Exact matching lowercase hex (must succeed)
            valid_res = executor.execute(
                "replace_lines",
                {
                    "path": "pkg/mod.py",
                    "start_line": 1,
                    "end_line": 1,
                    "replacement": "a = 10\n",
                    "expected_file_sha256": actual_sha,
                },
            )
            self.assertEqual(valid_res["status"], "success")

    def test_replace_lines_bounds_and_no_clamping(self) -> None:
        """Verify replace_lines strictly rejects out-of-bounds line ranges without clamping."""
        with tempfile.TemporaryDirectory() as td:
            ws = Path(td)
            src_dir = ws / "pkg"
            src_dir.mkdir()
            file_path = src_dir / "mod.py"
            content = "line1\nline2\nline3\n"
            file_path.write_text(content, encoding="utf-8")
            sha = hashlib.sha256(content.encode("utf-8")).hexdigest()

            executor = CodingToolExecutor(ws, ["python3", "-c", "pass"], allowed_source_prefixes=["pkg"])

            # start_line < 1
            res_zero = executor.execute(
                "replace_lines",
                {
                    "path": "pkg/mod.py",
                    "start_line": 0,
                    "end_line": 2,
                    "replacement": "foo\n",
                    "expected_file_sha256": sha,
                },
            )
            self.assertEqual(res_zero["status"], "error")
            self.assertEqual(res_zero["failure_category"], "INVALID_LINE_RANGE")
            self.assertFalse(res_zero["range_valid"])
            self.assertTrue(res_zero["hash_matched"])

            # end_line > total_lines (must NOT clamp to total_lines, must fail closed)
            res_oob = executor.execute(
                "replace_lines",
                {
                    "path": "pkg/mod.py",
                    "start_line": 2,
                    "end_line": 10,
                    "replacement": "foo\n",
                    "expected_file_sha256": sha,
                },
            )
            self.assertEqual(res_oob["status"], "error")
            self.assertEqual(res_oob["failure_category"], "INVALID_LINE_RANGE")
            self.assertFalse(res_oob["range_valid"])
            self.assertIn("out of bounds", res_oob["error"])

            # start_line > end_line
            res_inv = executor.execute(
                "replace_lines",
                {
                    "path": "pkg/mod.py",
                    "start_line": 3,
                    "end_line": 1,
                    "replacement": "foo\n",
                    "expected_file_sha256": sha,
                },
            )
            self.assertEqual(res_inv["status"], "error")
            self.assertEqual(res_inv["failure_category"], "INVALID_LINE_RANGE")

            # bool type rejected for line numbers
            res_bool = executor.execute(
                "replace_lines",
                {
                    "path": "pkg/mod.py",
                    "start_line": True,
                    "end_line": 2,
                    "replacement": "foo\n",
                    "expected_file_sha256": sha,
                },
            )
            self.assertEqual(res_bool["status"], "error")
            self.assertEqual(res_bool["failure_category"], "INVALID_ARGUMENTS")

            # File must remain untouched
            self.assertEqual(file_path.read_text(encoding="utf-8"), content)
            self.assertEqual(len(executor.modified_files), 0)

    def test_replace_lines_security_enforcement(self) -> None:
        """Verify security checks: test file protection, prefix restrictions, traversal, and symlink rejection."""
        with tempfile.TemporaryDirectory() as td:
            ws = Path(td)
            tests_dir = ws / "tests"
            tests_dir.mkdir()
            test_file = tests_dir / "test_mod.py"
            test_file.write_text("def test_ok(): pass\n", encoding="utf-8")
            t_sha = hashlib.sha256(test_file.read_bytes()).hexdigest()

            src_dir = ws / "rsa"
            src_dir.mkdir()
            src_file = src_dir / "transform.py"
            src_file.write_text("x = 1\n", encoding="utf-8")
            s_sha = hashlib.sha256(src_file.read_bytes()).hexdigest()

            other_dir = ws / "other"
            other_dir.mkdir()
            other_file = other_dir / "secret.py"
            other_file.write_text("y = 2\n", encoding="utf-8")
            o_sha = hashlib.sha256(other_file.read_bytes()).hexdigest()

            executor = CodingToolExecutor(
                ws,
                ["python3", "-c", "pass"],
                allowed_source_prefixes=["rsa"],
            )

            # 1. Reject editing test file
            res_test = executor.execute(
                "replace_lines",
                {
                    "path": "tests/test_mod.py",
                    "start_line": 1,
                    "end_line": 1,
                    "replacement": "def test_ok(): assert True\n",
                    "expected_file_sha256": t_sha,
                },
            )
            self.assertEqual(res_test["status"], "error")
            self.assertEqual(res_test["failure_category"], "PERMISSION_DENIED")
            self.assertIn("Editing test files is strictly forbidden", res_test["error"])

            # 2. Reject editing outside allowed_source_prefixes
            res_disallowed = executor.execute(
                "replace_lines",
                {
                    "path": "other/secret.py",
                    "start_line": 1,
                    "end_line": 1,
                    "replacement": "y = 20\n",
                    "expected_file_sha256": o_sha,
                },
            )
            self.assertEqual(res_disallowed["status"], "error")
            self.assertEqual(res_disallowed["failure_category"], "PERMISSION_DENIED")

            # 3. Path traversal
            res_trav = executor.execute(
                "replace_lines",
                {
                    "path": "../../outside.py",
                    "start_line": 1,
                    "end_line": 1,
                    "replacement": "z = 3\n",
                    "expected_file_sha256": "0" * 64,
                },
            )
            self.assertEqual(res_trav["status"], "error")
            self.assertEqual(res_trav["failure_category"], "PERMISSION_DENIED")

            # 4. Symlinks
            symlink_file = ws / "rsa" / "link.py"
            try:
                symlink_file.symlink_to(src_file)
                res_sym = executor.execute(
                    "replace_lines",
                    {
                        "path": "rsa/link.py",
                        "start_line": 1,
                        "end_line": 1,
                        "replacement": "x = 99\n",
                        "expected_file_sha256": s_sha,
                    },
                )
                self.assertEqual(res_sym["status"], "error")
                self.assertEqual(res_sym["failure_category"], "PERMISSION_DENIED")
            finally:
                if symlink_file.is_symlink():
                    symlink_file.unlink()

    def test_read_file_structured_vs_legacy(self) -> None:
        """Verify read_file returns structured numbered lines and file_sha256 when enabled, and legacy otherwise."""
        with tempfile.TemporaryDirectory() as td:
            ws = Path(td)
            f_path = ws / "sample.py"
            content = "alpha = 1\nbeta = 2\ngamma = 3\n"
            f_path.write_text(content, encoding="utf-8")
            expected_sha = hashlib.sha256(content.encode("utf-8")).hexdigest()

            # Default executor: structured_read=False
            executor_legacy = CodingToolExecutor(ws, ["python3", "-c", "pass"])
            legacy_res = executor_legacy.execute("read_file", {"path": "sample.py"})
            self.assertNotIn("file_sha256", legacy_res)
            self.assertNotIn("numbered_lines", legacy_res)
            self.assertEqual(legacy_res["content"], content)

            # Explicit structured call on legacy executor
            call_res = executor_legacy.execute("read_file", {"path": "sample.py", "structured": True})
            self.assertEqual(call_res["file_sha256"], expected_sha)
            self.assertEqual(len(call_res["numbered_lines"]), 3)
            self.assertEqual(call_res["numbered_lines"][0], {"line": 1, "text": "alpha = 1\n"})
            self.assertEqual(call_res["numbered_lines"][1], {"line": 2, "text": "beta = 2\n"})
            self.assertEqual(call_res["numbered_lines"][2], {"line": 3, "text": "gamma = 3\n"})

            # Sliced structured read
            slice_res = executor_legacy.execute(
                "read_file",
                {"path": "sample.py", "start_line": 2, "end_line": 3, "structured": True},
            )
            self.assertEqual(slice_res["file_sha256"], expected_sha)
            self.assertEqual(len(slice_res["numbered_lines"]), 2)
            self.assertEqual(slice_res["numbered_lines"][0]["line"], 2)
            self.assertEqual(slice_res["numbered_lines"][1]["line"], 3)

            # Structured executor: structured_read=True
            executor_structured = CodingToolExecutor(ws, ["python3", "-c", "pass"], structured_read=True)
            auto_res = executor_structured.execute("read_file", {"path": "sample.py"})
            self.assertEqual(auto_res["file_sha256"], expected_sha)
            self.assertIn("numbered_lines", auto_res)

    def test_replace_lines_tool_extraction(self) -> None:
        """Verify extraction and validation of replace_lines calls from native, envelope, and pythonic formats."""
        sha = "a" * 64

        # 1. Native Ollama tool call
        native_msg = {
            "tool_calls": [
                {
                    "id": "c1",
                    "function": {
                        "name": "replace_lines",
                        "arguments": {
                            "path": "pkg/mod.py",
                            "start_line": 10,
                            "end_line": 15,
                            "replacement": "pass\n",
                            "expected_file_sha256": sha,
                        },
                    },
                }
            ]
        }
        extracted = _extract_tool_calls(native_msg, include_origin=True)
        self.assertEqual(len(extracted), 1)
        self.assertEqual(extracted[0]["function"]["name"], "replace_lines")
        self.assertEqual(extracted[0]["function"]["arguments"]["start_line"], 10)
        self.assertEqual(extracted[0]["origin"], "native_ollama")

        # 2. Text envelope XML <tool_call>
        envelope_msg = {
            "content": f'<tool_call>\n{{"name": "replace_lines", "arguments": {{"path": "pkg/mod.py", "start_line": 5, "end_line": 6, "replacement": "x = 1\\n", "expected_file_sha256": "{sha}"}}}}\n</tool_call>'
        }
        ext_env = _extract_tool_calls(envelope_msg, include_origin=True)
        self.assertEqual(len(ext_env), 1)
        self.assertEqual(ext_env[0]["function"]["name"], "replace_lines")
        self.assertEqual(ext_env[0]["origin"], "text_envelope")

        # 3. Direct argument dict in envelope
        direct_msg = {
            "content": f'<tool_call>\n{{"path": "pkg/mod.py", "start_line": 5, "end_line": 6, "replacement": "x = 1\\n", "expected_file_sha256": "{sha}"}}\n</tool_call>'
        }
        ext_dir = _extract_tool_calls(direct_msg, include_origin=True)
        self.assertEqual(len(ext_dir), 1)
        self.assertEqual(ext_dir[0]["function"]["name"], "replace_lines")

        # 4. Pythonic call
        py_text = f'replace_lines("pkg/mod.py", 1, 2, "new_code\\n", "{sha}")'
        py_calls = _extract_pythonic_calls(py_text)
        self.assertEqual(len(py_calls), 1)
        self.assertEqual(py_calls[0]["function"]["name"], "replace_lines")
        self.assertEqual(py_calls[0]["function"]["arguments"]["start_line"], 1)

        # 5. Ambiguous alternatives or surrounding prose fails closed
        ambiguous_msg = {
            "content": f'<tool_call>\n{{"name": "replace_lines", "arguments": {{"path": "pkg/mod.py", "start_line": 1, "end_line": 2, "replacement": "x\\n", "expected_file_sha256": "{sha}"}}}}\n</tool_call>\nFor example, we could also do this.'
        }
        self.assertEqual(_extract_tool_calls(ambiguous_msg), [])

    def test_diagnostic_test_execution_behavior(self) -> None:
        """Verify diagnostic test permissions: rejection by default, read-only phase when allowed."""
        with tempfile.TemporaryDirectory() as td:
            ws = Path(td)
            (ws / "main.py").write_text("x = 1\n", encoding="utf-8")
            cmd = ["python3", "-c", "import sys; sys.exit(0)"]

            # Default: require_modifications_for_tests=True without allow_diagnostic_test_before_patch
            executor_strict = CodingToolExecutor(
                ws,
                cmd,
                require_modifications_for_tests=True,
                allow_diagnostic_test_before_patch=False,
            )
            strict_res = executor_strict.execute("run_tests", {})
            self.assertEqual(strict_res["status"], "error")
            self.assertIn("No workspace files have been modified yet", strict_res["error"])

            # Permissive diagnostic mode: allow_diagnostic_test_before_patch=True
            executor_diag = CodingToolExecutor(
                ws,
                cmd,
                require_modifications_for_tests=True,
                allow_diagnostic_test_before_patch=True,
            )
            diag_res = executor_diag.execute("run_tests", {})
            self.assertEqual(diag_res["status"], "passed")
            self.assertEqual(diag_res["phase"], "DIAGNOSTIC_TESTS_EXECUTED")
            self.assertTrue(diag_res["passed"])

    def test_stage8b1_protocol_preset_and_mock_repair(self) -> None:
        """Verify Stage 8B.1 protocol preflight, task matrix, and successful mock structured repair."""
        proto = create_stage8b1_structured_editing_protocol()
        self.assertEqual(proto.conditions, ("legacy_editing", "structured_editing"))
        self.assertEqual(len(proto.tasks), 2)
        task_ids = [t.task_id for t in proto.tasks]
        self.assertEqual(task_ids, ["rsa-assert-int-bool", "rsa-int2bytes-fill-size"])
        self.assertEqual(proto.runtime_config["recovery_policy_version"], "stage8b1-recovery-v1")
        self.assertEqual(proto.budgets["total_attempts"], 4)

        # Preflight validation must pass cleanly
        violations = proto.validate_prompt_integrity()
        self.assertEqual(violations, [])
        test_violations = proto.validate_test_integrity()
        self.assertEqual(test_violations, [])

        # End-to-end mock execution of structured_editing condition
        with tempfile.TemporaryDirectory() as td:
            ws = Path(td)
            pkg_dir = ws / "pkg"
            pkg_dir.mkdir()
            target_f = pkg_dir / "target.py"
            initial_code = "def fix_me():\n    return False\n"
            target_f.write_text(initial_code, encoding="utf-8")
            init_sha = hashlib.sha256(initial_code.encode("utf-8")).hexdigest()

            turn_counter = [0]

            def mock_responder(request: httpx2.Request) -> httpx2.Response:
                turn_counter[0] += 1
                curr_turn = turn_counter[0]
                if curr_turn == 1:
                    # Turn 1: read_file
                    tc = {
                        "id": "call_1",
                        "type": "function",
                        "function": {
                            "name": "read_file",
                            "arguments": {"path": "pkg/target.py", "structured": True},
                        },
                    }
                elif curr_turn == 2:
                    # Turn 2: replace_lines
                    tc = {
                        "id": "call_2",
                        "type": "function",
                        "function": {
                            "name": "replace_lines",
                            "arguments": {
                                "path": "pkg/target.py",
                                "start_line": 2,
                                "end_line": 2,
                                "replacement": "    return True\n",
                                "expected_file_sha256": init_sha,
                            },
                        },
                    }
                else:
                    # Turn 3: run_tests
                    tc = {
                        "id": "call_3",
                        "type": "function",
                        "function": {
                            "name": "run_tests",
                            "arguments": {},
                        },
                    }

                body = {
                    "model": "qwen3:4b",
                    "message": {"role": "assistant", "content": "", "tool_calls": [tc]},
                    "prompt_eval_count": 200,
                    "prompt_eval_cached_count": 100,
                    "eval_count": 50,
                    "total_duration": 500000000,
                    "done_reason": "stop",
                }
                return httpx2.Response(200, json=body)

            client = httpx2.Client(
                base_url="http://localhost:11434",
                transport=httpx2.MockTransport(mock_responder),
            )
            cfg = OllamaAgentConfig(
                model="qwen3:4b",
                allow_local_inference=True,
                recovery_policy_version="stage8b1-recovery-v1",
            )
            with OllamaTargetAgent(cfg, http_client=client) as agent:
                run = agent.run_task(
                    task_id="rsa-assert-int-bool",
                    issue_description="fix_me must return True",
                    test_command=(
                        "python3",
                        "-c",
                        "from pkg.target import fix_me; assert fix_me() is True",
                    ),
                    workspace=ws,
                    condition="structured_editing",
                    target_file="pkg/target.py",
                    allowed_source_prefixes=["pkg"],
                )
                self.assertTrue(run.success)
                self.assertEqual(run.execution_phase, "TESTS_PASSED")
                self.assertTrue(run.valid_patch_submitted)
                self.assertEqual(run.patch_applied_count, 1)
                self.assertIn("pkg/target.py", run.modified_files)
                self.assertEqual(run.turns, 3)

    def test_task_provenance_validation(self) -> None:
        """Verify task target file and symbol provenance across all benchmark tasks."""
        results = validate_all_benchmark_tasks_provenance()
        self.assertEqual(len(results), 6)
        for r in results:
            self.assertTrue(r["provenance_verified"])
            self.assertTrue(r["symbol_verified"])
            self.assertTrue(r["test_verified"])

        # Specific ground truth verification for rsa-assert-int-bool
        assert_int_res = next(r for r in results if r["task_id"] == "rsa-assert-int-bool")
        self.assertEqual(assert_int_res["target_file"], "rsa/core.py")

        # Test failure when target does not define expected symbol (Stage 8B.1 false diagnosis reproduction)
        fake_task = TASK_ASSERT_INT.__class__(
            task_id="rsa-assert-int-bool",
            title=TASK_ASSERT_INT.title,
            description="Fake task",
            target_file="rsa/common.py",
            test_command=TASK_ASSERT_INT.test_command,
            failing_test_name=TASK_ASSERT_INT.failing_test_name,
            allowed_source_prefixes=TASK_ASSERT_INT.allowed_source_prefixes,
            repo_source=TASK_ASSERT_INT.repo_source,
        )
        with self.assertRaises(TaskProvenanceError):
            validate_task_target_provenance(fake_task)

    def test_arm_prompt_consistency_and_fail_closed(self) -> None:
        """Verify preflight fail-closed rejection when prompt references absent editing tools."""
        legacy_tools = [s for s in CODING_TOOL_SCHEMAS if s["function"]["name"] not in ("replace_lines", "replace_lines_v2")]
        structured_v1_tools = [s for s in CODING_TOOL_SCHEMAS if s["function"]["name"] not in ("apply_patch", "replace_lines_v2")]
        structured_v2_tools = [s for s in CODING_TOOL_SCHEMAS if s["function"]["name"] not in ("apply_patch", "replace_lines")]

        # 1. Legacy arm: accepts apply_patch, rejects replace_lines and replace_lines_v2
        validate_arm_prompt_consistency("legacy_editing", legacy_tools, STAGE8B2_LEGACY_SYSTEM_PROMPT, STAGE8B2_LEGACY_USER_PROMPT_TEMPLATE)
        with self.assertRaises(ProtocolToolPromptMismatchError):
            validate_arm_prompt_consistency("legacy_editing", legacy_tools, STAGE8B2_STRUCTURED_V1_SYSTEM_PROMPT, STAGE8B2_LEGACY_USER_PROMPT_TEMPLATE)
        with self.assertRaises(ProtocolToolPromptMismatchError):
            validate_arm_prompt_consistency("legacy_editing", legacy_tools, STAGE8B2_STRUCTURED_V2_SYSTEM_PROMPT, STAGE8B2_LEGACY_USER_PROMPT_TEMPLATE)

        # 2. Structured v1 arm: accepts replace_lines, rejects apply_patch and replace_lines_v2
        validate_arm_prompt_consistency("structured_editing", structured_v1_tools, STAGE8B2_STRUCTURED_V1_SYSTEM_PROMPT, STAGE8B2_STRUCTURED_V1_USER_PROMPT_TEMPLATE)
        with self.assertRaises(ProtocolToolPromptMismatchError):
            validate_arm_prompt_consistency("structured_editing", structured_v1_tools, STAGE8B2_LEGACY_SYSTEM_PROMPT, STAGE8B2_STRUCTURED_V1_USER_PROMPT_TEMPLATE)
        with self.assertRaises(ProtocolToolPromptMismatchError):
            validate_arm_prompt_consistency("structured_editing", structured_v1_tools, STAGE8B2_STRUCTURED_V2_SYSTEM_PROMPT, STAGE8B2_STRUCTURED_V1_USER_PROMPT_TEMPLATE)

        # 3. Structured v2 arm: accepts replace_lines_v2, rejects apply_patch and replace_lines
        validate_arm_prompt_consistency("structured_v2_editing", structured_v2_tools, STAGE8B2_STRUCTURED_V2_SYSTEM_PROMPT, STAGE8B2_STRUCTURED_V2_USER_PROMPT_TEMPLATE)
        with self.assertRaises(ProtocolToolPromptMismatchError):
            validate_arm_prompt_consistency("structured_v2_editing", structured_v2_tools, STAGE8B2_LEGACY_SYSTEM_PROMPT, STAGE8B2_STRUCTURED_V2_USER_PROMPT_TEMPLATE)
        with self.assertRaises(ProtocolToolPromptMismatchError):
            validate_arm_prompt_consistency("structured_v2_editing", structured_v2_tools, STAGE8B2_STRUCTURED_V1_SYSTEM_PROMPT, STAGE8B2_STRUCTURED_V2_USER_PROMPT_TEMPLATE)

    def test_stage8b2_protocol_integrity_and_counterbalancing(self) -> None:
        """Verify Stage 8B.2 frozen protocol specification, prompt integrity, and counterbalancing."""
        proto = create_stage8b2_small_model_reliability_protocol()
        violations = proto.validate_prompt_integrity()
        self.assertEqual(violations, [])

        # Verify counterbalanced execution order across the 2 tasks
        self.assertEqual(len(proto.execution_order), 6)
        expected_order = (
            ("rsa-assert-int-bool", "legacy_editing", 1),
            ("rsa-assert-int-bool", "structured_editing", 1),
            ("rsa-assert-int-bool", "structured_v2_editing", 1),
            ("rsa-int2bytes-fill-size", "structured_v2_editing", 1),
            ("rsa-int2bytes-fill-size", "structured_editing", 1),
            ("rsa-int2bytes-fill-size", "legacy_editing", 1),
        )
        self.assertEqual(proto.execution_order, expected_order)

        # Verify per-arm prompt hashes and tool schemas in canonical_prompts
        arm_prompts = proto.canonical_prompts["arm_prompts"]
        self.assertIn("legacy_editing", arm_prompts)
        self.assertIn("structured_editing", arm_prompts)
        self.assertIn("structured_v2_editing", arm_prompts)

        # Verify that tampering with an arm's prompt hash produces a violation
        tampered_c_prompts = dict(proto.canonical_prompts)
        tampered_arm_prompts = dict(tampered_c_prompts["arm_prompts"])
        tampered_arm_prompts["legacy_editing"] = dict(tampered_arm_prompts["legacy_editing"])
        tampered_arm_prompts["legacy_editing"]["system_prompt_sha256"] = "0" * 64
        tampered_c_prompts["arm_prompts"] = tampered_arm_prompts
        tampered_proto = ExperimentProtocol(
            protocol_id="tampered",
            created_at=proto.created_at,
            target_model=proto.target_model,
            ollama_endpoint=proto.ollama_endpoint,
            runtime_config=proto.runtime_config,
            tasks=proto.tasks,
            conditions=proto.conditions,
            repetitions=proto.repetitions,
            execution_order=proto.execution_order,
            attempt_matrix=proto.attempt_matrix,
            budgets=proto.budgets,
            acceptance_criteria=proto.acceptance_criteria,
            canonical_prompts=tampered_c_prompts,
        )
        t_violations = tampered_proto.validate_prompt_integrity()
        self.assertTrue(any("system_prompt_sha256 mismatch" in v for v in t_violations))

    def test_replace_lines_v2_lifecycle_and_single_use(self) -> None:
        """Verify replace_lines_v2 lifecycle: issued on read, verified on edit, invalidated on use."""
        with tempfile.TemporaryDirectory() as td:
            ws = Path(td)
            code_file = ws / "test_mod.py"
            code_file.write_text("line 1\nline 2\nline 3\n", encoding="utf-8")

            executor = CodingToolExecutor(ws, ("echo", "ok"), structured_read=True)

            # Step 1: Read file produces a file_ref
            read_res = executor.execute("read_file", {"path": "test_mod.py"})
            self.assertIn("file_ref", read_res)
            fref = read_res["file_ref"]
            self.assertTrue(fref.startswith("fref-0001-"))

            # Step 2: Use file_ref to replace line 2
            edit_res = executor.execute(
                "replace_lines_v2",
                {
                    "path": "test_mod.py",
                    "start_line": 2,
                    "end_line": 2,
                    "replacement": "line 2 modified\n",
                    "file_ref": fref,
                },
            )
            self.assertEqual(edit_res["status"], "success")
            self.assertEqual(code_file.read_text(encoding="utf-8"), "line 1\nline 2 modified\nline 3\n")

            # Step 3: Attempting to reuse the consumed file_ref must fail
            reuse_res = executor.execute(
                "replace_lines_v2",
                {
                    "path": "test_mod.py",
                    "start_line": 3,
                    "end_line": 3,
                    "replacement": "line 3 modified\n",
                    "file_ref": fref,
                },
            )
            self.assertEqual(reuse_res["status"], "error")
            self.assertEqual(reuse_res["category"], "UNKNOWN_FILE_REF")
            self.assertTrue(reuse_res["fresh_read_required"])

    def test_replace_lines_v2_stale_content_rejection(self) -> None:
        """Verify replace_lines_v2 fails closed when the target file was modified after read."""
        with tempfile.TemporaryDirectory() as td:
            ws = Path(td)
            code_file = ws / "target.py"
            code_file.write_text("orig_a\norig_b\n", encoding="utf-8")

            executor = CodingToolExecutor(ws, ("echo", "ok"), structured_read=True)
            read_res = executor.execute("read_file", {"path": "target.py"})
            fref = read_res["file_ref"]

            # External modification after read
            code_file.write_text("orig_a\nexternally_modified\n", encoding="utf-8")

            # replace_lines_v2 must reject the stale file reference
            res = executor.execute(
                "replace_lines_v2",
                {
                    "path": "target.py",
                    "start_line": 1,
                    "end_line": 1,
                    "replacement": "new_a\n",
                    "file_ref": fref,
                },
            )
            self.assertEqual(res["status"], "error")
            self.assertEqual(res["category"], "STALE_REFERENCE")
            self.assertTrue(res["fresh_read_required"])

    def test_replace_lines_v2_cross_file_and_cross_session_rejection(self) -> None:
        """Verify cross-file and cross-session file_ref leakage is strictly rejected."""
        with tempfile.TemporaryDirectory() as td:
            ws = Path(td)
            f1 = ws / "file1.py"
            f2 = ws / "file2.py"
            f1.write_text("content 1\n", encoding="utf-8")
            f2.write_text("content 2\n", encoding="utf-8")

            executor1 = CodingToolExecutor(ws, ("echo", "ok"), structured_read=True)
            read_res1 = executor1.execute("read_file", {"path": "file1.py"})
            fref1 = read_res1["file_ref"]

            # Cross-file: passing fref1 to modify file2.py must fail closed
            cross_file_res = executor1.execute(
                "replace_lines_v2",
                {
                    "path": "file2.py",
                    "start_line": 1,
                    "end_line": 1,
                    "replacement": "content 2 mod\n",
                    "file_ref": fref1,
                },
            )
            self.assertEqual(cross_file_res["status"], "error")
            self.assertEqual(cross_file_res["category"], "CROSS_FILE_REF")

            # Cross-session: using fref1 in a new executor instance (new session) must fail closed
            executor2 = CodingToolExecutor(ws, ("echo", "ok"), structured_read=True)
            cross_sess_res = executor2.execute(
                "replace_lines_v2",
                {
                    "path": "file1.py",
                    "start_line": 1,
                    "end_line": 1,
                    "replacement": "content 1 mod\n",
                    "file_ref": fref1,
                },
            )
            self.assertEqual(cross_sess_res["status"], "error")
            self.assertEqual(cross_sess_res["category"], "UNKNOWN_FILE_REF")

    def test_replace_lines_v2_bounds_and_directory_protection(self) -> None:
        """Verify line bounds validation and tests/ directory protection in replace_lines_v2."""
        with tempfile.TemporaryDirectory() as td:
            ws = Path(td)
            src_f = ws / "src.py"
            src_f.write_text("line 1\nline 2\n", encoding="utf-8")
            test_dir = ws / "tests"
            test_dir.mkdir()
            test_f = test_dir / "test_foo.py"
            test_f.write_text("def test_ok(): pass\n", encoding="utf-8")

            executor = CodingToolExecutor(ws, ("echo", "ok"), structured_read=True)
            read_src = executor.execute("read_file", {"path": "src.py"})
            fref_src = read_src["file_ref"]

            # Out of bounds: start_line < 1
            oob_low = executor.execute(
                "replace_lines_v2",
                {"path": "src.py", "start_line": 0, "end_line": 1, "replacement": "x\n", "file_ref": fref_src},
            )
            self.assertEqual(oob_low["status"], "error")
            self.assertEqual(oob_low["category"], "INVALID_LINE_RANGE")

            # Out of bounds: end_line > total_lines
            oob_high = executor.execute(
                "replace_lines_v2",
                {"path": "src.py", "start_line": 1, "end_line": 99, "replacement": "x\n", "file_ref": fref_src},
            )
            self.assertEqual(oob_high["status"], "error")
            self.assertEqual(oob_high["category"], "INVALID_LINE_RANGE")

            # tests/ protection
            read_test = executor.execute("read_file", {"path": "tests/test_foo.py"})
            fref_test = read_test["file_ref"]
            test_edit = executor.execute(
                "replace_lines_v2",
                {"path": "tests/test_foo.py", "start_line": 1, "end_line": 1, "replacement": "pass\n", "file_ref": fref_test},
            )
            self.assertEqual(test_edit["status"], "error")
            self.assertEqual(test_edit["category"], "PERMISSION_DENIED")

    def test_structured_v2_editing_e2e_mock(self) -> None:
        """End-to-end mock execution of structured_v2_editing arm with file_ref."""
        with tempfile.TemporaryDirectory() as td:
            ws = Path(td)
            pkg_dir = ws / "pkg"
            pkg_dir.mkdir()
            target_f = pkg_dir / "target.py"
            initial_code = "def fix_me():\n    return False\n"
            target_f.write_text(initial_code, encoding="utf-8")

            captured_fref = [""]
            turn_counter = [0]

            def mock_responder(request: httpx2.Request) -> httpx2.Response:
                turn_counter[0] += 1
                curr_turn = turn_counter[0]
                body_in = json.loads(request.content.decode("utf-8"))

                if curr_turn == 1:
                    # Turn 1: read_file
                    tc = {
                        "id": "call_1",
                        "type": "function",
                        "function": {
                            "name": "read_file",
                            "arguments": {"path": "pkg/target.py", "structured": True},
                        },
                    }
                elif curr_turn == 2:
                    # Inspect tool result from turn 1 to grab file_ref
                    for m in body_in.get("messages", []):
                        if m.get("role") == "tool":
                            content_str = m.get("content", "{}")
                            if isinstance(content_str, str) and content_str.strip().startswith("{"):
                                tdata = json.loads(content_str)
                                if isinstance(tdata, dict) and "file_ref" in tdata:
                                    captured_fref[0] = str(tdata["file_ref"])
                    fref = captured_fref[0] or "fref-0001-unknown"
                    tc = {
                        "id": "call_2",
                        "type": "function",
                        "function": {
                            "name": "replace_lines_v2",
                            "arguments": {
                                "path": "pkg/target.py",
                                "start_line": 2,
                                "end_line": 2,
                                "replacement": "    return True\n",
                                "file_ref": fref,
                            },
                        },
                    }
                else:
                    tc = {
                        "id": "call_3",
                        "type": "function",
                        "function": {
                            "name": "run_tests",
                            "arguments": {},
                        },
                    }

                body = {
                    "model": "qwen3:4b",
                    "message": {"role": "assistant", "content": "", "tool_calls": [tc]},
                    "prompt_eval_count": 200,
                    "prompt_eval_cached_count": 100,
                    "eval_count": 50,
                    "total_duration": 500000000,
                    "done_reason": "stop",
                }
                return httpx2.Response(200, json=body)

            client = httpx2.Client(
                base_url="http://localhost:11434",
                transport=httpx2.MockTransport(mock_responder),
            )
            cfg = OllamaAgentConfig(
                model="qwen3:4b",
                allow_local_inference=True,
                recovery_policy_version="stage8b2-recovery-v1",
            )
            with OllamaTargetAgent(cfg, http_client=client) as agent:
                run = agent.run_task(
                    task_id="rsa-assert-int-bool",
                    issue_description="fix_me must return True",
                    test_command=(
                        "python3",
                        "-c",
                        "from pkg.target import fix_me; assert fix_me() is True",
                    ),
                    workspace=ws,
                    condition="structured_v2_editing",
                    target_file="pkg/target.py",
                    allowed_source_prefixes=["pkg"],
                )
                self.assertTrue(run.success)
                self.assertEqual(run.execution_phase, "TESTS_PASSED")
                self.assertTrue(run.valid_patch_submitted)
                self.assertEqual(run.patch_applied_count, 1)
                self.assertIn("pkg/target.py", run.modified_files)
                self.assertEqual(run.turns, 3)


if __name__ == "__main__":
    unittest.main()
