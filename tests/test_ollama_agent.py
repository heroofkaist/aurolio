"""Tests for OllamaTargetAgent, CodingToolExecutor, and patch validation."""
from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

import httpx2

from tokenpilot.ollama_agent import (
    CodingToolExecutor,
    OllamaAgentConfig,
    OllamaTargetAgent,
    _extract_tool_calls,
)


class CodingToolExecutorTests(unittest.TestCase):
    def setUp(self) -> None:
        self.temp_dir = tempfile.TemporaryDirectory()
        self.workspace = Path(self.temp_dir.name)
        (self.workspace / "sub").mkdir()
        (self.workspace / "test.py").write_text("def foo():\n    return 42\n", encoding="utf-8")
        (self.workspace / "sub" / "helper.py").write_text(
            "# helper code\ndef bar():\n    return 'hello'\n",
            encoding="utf-8",
        )
        self.test_command = ["python3", "-c", "import sys; sys.exit(0)"]
        self.executor = CodingToolExecutor(self.workspace, self.test_command)

    def tearDown(self) -> None:
        self.temp_dir.cleanup()

    def test_list_files(self) -> None:
        result = self.executor.execute("list_files", {})
        self.assertIn("test.py", result["files"])
        self.assertIn("sub/helper.py", result["files"])

    def test_search_code(self) -> None:
        result = self.executor.execute("search_code", {"query": "foo"})
        self.assertEqual(result["query"], "foo")
        self.assertEqual(len(result["matches"]), 1)
        self.assertEqual(result["matches"][0]["path"], "test.py")
        self.assertEqual(result["matches"][0]["line_number"], 1)

    def test_read_file_full_and_sliced(self) -> None:
        full = self.executor.execute("read_file", {"path": "test.py"})
        self.assertEqual(full["total_lines"], 2)
        self.assertEqual(full["content"], "def foo():\n    return 42\n")

        sliced = self.executor.execute(
            "read_file",
            {"path": "test.py", "start_line": 2, "end_line": 2},
        )
        self.assertEqual(sliced["content"], "    return 42\n")

    def test_apply_patch_success(self) -> None:
        result = self.executor.execute(
            "apply_patch",
            {
                "path": "test.py",
                "target": "return 42",
                "replacement": "return 100",
            },
        )
        self.assertEqual(result["status"], "success")
        self.assertIn("test.py", self.executor.modified_files)
        updated = (self.workspace / "test.py").read_text(encoding="utf-8")
        self.assertEqual(updated, "def foo():\n    return 100\n")

    def test_apply_patch_missing_target_fails(self) -> None:
        result = self.executor.execute(
            "apply_patch",
            {
                "path": "test.py",
                "target": "nonexistent_code",
                "replacement": "replacement",
            },
        )
        self.assertEqual(result["status"], "error")
        self.assertIn("not found", result["error"].lower())

    def test_apply_patch_duplicate_target_fails(self) -> None:
        (self.workspace / "dup.py").write_text("line\nline\n", encoding="utf-8")
        result = self.executor.execute(
            "apply_patch",
            {
                "path": "dup.py",
                "target": "line",
                "replacement": "replacement",
            },
        )
        self.assertEqual(result["status"], "error")
        self.assertIn("occurs 2 times", result["error"])

    def test_path_traversal_rejected(self) -> None:
        with self.assertRaises(PermissionError):
            self.executor._resolve_safe_path("../outside.txt")

        result_read = self.executor.execute("read_file", {"path": "../outside.txt"})
        self.assertEqual(result_read["status"], "error")
        self.assertEqual(result_read["error_type"], "PermissionError")

        result_patch = self.executor.execute(
            "apply_patch",
            {"path": "../../secret.txt", "target": "a", "replacement": "b"},
        )
        self.assertEqual(result_patch["status"], "error")
        self.assertEqual(result_patch["error_type"], "PermissionError")

    def test_run_tests_passes_and_fails(self) -> None:
        pass_exec = CodingToolExecutor(
            self.workspace,
            ["python3", "-c", "import sys; sys.exit(0)"],
        )
        res_pass = pass_exec.execute("run_tests", {})
        self.assertEqual(res_pass["status"], "passed")
        self.assertTrue(res_pass["passed"])

        fail_exec = CodingToolExecutor(
            self.workspace,
            ["python3", "-c", "import sys; sys.exit(1)"],
        )
        res_fail = fail_exec.execute("run_tests", {})
        self.assertEqual(res_fail["status"], "failed")
        self.assertFalse(res_fail["passed"])

    def test_tool_pipeline_sequential_flow_and_safeguards(self) -> None:
        """Deterministic offline pipeline test verifying read_file -> apply_patch -> run_tests flow and safeguards."""
        telemetry_events = []
        pipe_exec = CodingToolExecutor(
            self.workspace,
            self.test_command,
            telemetry=telemetry_events,
            allowed_source_prefixes=("test.py", "sub/"),
        )

        # 1. read_file
        read_res = pipe_exec.execute("read_file", {"path": "test.py"})
        self.assertIn("content", read_res)
        self.assertIn("def foo():", read_res["content"])

        # 2. apply_patch rejects editing test files
        (self.workspace / "tests").mkdir()
        (self.workspace / "tests" / "test_suite.py").write_text("def test_one(): pass\n", encoding="utf-8")
        test_edit_res = pipe_exec.execute(
            "apply_patch",
            {"path": "tests/test_suite.py", "target": "pass", "replacement": "return"},
        )
        self.assertEqual(test_edit_res["status"], "error")
        self.assertEqual(test_edit_res["error_type"], "PermissionError")
        self.assertIn("forbidden", test_edit_res["error"])

        # 3. apply_patch rejects non-allowlisted prefix
        (self.workspace / "other.py").write_text("y = 1\n", encoding="utf-8")
        pfx_res = pipe_exec.execute(
            "apply_patch",
            {"path": "other.py", "target": "y = 1", "replacement": "y = 2"},
        )
        self.assertEqual(pfx_res["status"], "error")
        self.assertEqual(pfx_res["error_type"], "PermissionError")

        # 4. apply_patch rejects missing target
        missing_res = pipe_exec.execute(
            "apply_patch",
            {"path": "test.py", "target": "nonexistent_code()", "replacement": "new_code()"},
        )
        self.assertEqual(missing_res["status"], "error")
        self.assertIn("not found", missing_res["error"].lower())

        # 5. apply_patch rejects path traversal
        traversal_res = pipe_exec.execute(
            "apply_patch",
            {"path": "../escape.py", "target": "a", "replacement": "b"},
        )
        self.assertEqual(traversal_res["status"], "error")
        self.assertEqual(traversal_res["error_type"], "PermissionError")

        # 6. apply_patch succeeds with exact unique target
        patch_res = pipe_exec.execute(
            "apply_patch",
            {"path": "test.py", "target": "return 42\n", "replacement": "return 999\n"},
        )
        self.assertEqual(patch_res["status"], "success")
        self.assertIn("test.py", pipe_exec.modified_files)
        self.assertEqual((self.workspace / "test.py").read_text(encoding="utf-8"), "def foo():\n    return 999\n")

        # 7. run_tests verifies fix
        test_exec = CodingToolExecutor(
            self.workspace,
            ["python3", "-c", "with open('test.py') as f: assert '999' in f.read()"],
            telemetry=telemetry_events,
        )
        run_res = test_exec.execute("run_tests", {})
        self.assertEqual(run_res["status"], "passed")
        self.assertTrue(run_res["passed"])

        # 8. Telemetry integrity
        self.assertIsNotNone(pipe_exec.telemetry)
        self.assertGreater(len(pipe_exec.telemetry), 4)
        for event in pipe_exec.telemetry:
            self.assertIn(event.tool_name, ("read_file", "apply_patch", "run_tests", "list_files", "search_code"))
            self.assertIsNotNone(event.arguments_sha256)
            self.assertGreaterEqual(event.duration_ms, 0.0)


class OllamaTargetAgentTests(unittest.TestCase):
    def setUp(self) -> None:
        self.temp_dir = tempfile.TemporaryDirectory()
        self.workspace = Path(self.temp_dir.name)
        (self.workspace / "main.py").write_text("x = 1\n", encoding="utf-8")
        self.test_command = ["python3", "-c", "import sys; sys.exit(0)"]

    def tearDown(self) -> None:
        self.temp_dir.cleanup()

    def test_config_requires_local_loopback(self) -> None:
        with self.assertRaises(ValueError):
            OllamaAgentConfig(endpoint="https://api.ollama.com")

        with self.assertRaises(ValueError):
            OllamaAgentConfig(endpoint="http://192.168.1.5:11434")

    def test_agent_requires_allow_local_inference_or_mock(self) -> None:
        config = OllamaAgentConfig(allow_local_inference=False)
        with self.assertRaises(PermissionError):
            OllamaTargetAgent(config)

    def test_multi_turn_mock_conversation(self) -> None:
        turn_counter = 0

        def mock_responder(request: httpx2.Request) -> httpx2.Response:
            nonlocal turn_counter
            turn_counter += 1
            json.loads(request.read())

            if turn_counter == 1:
                # Assistant calls apply_patch
                return httpx2.Response(
                    200,
                    request=request,
                    json={
                        "model": "qwen3:4b",
                        "message": {
                            "role": "assistant",
                            "content": "Let me patch the file.",
                            "tool_calls": [
                                {
                                    "id": "call_1",
                                    "function": {
                                        "name": "apply_patch",
                                        "arguments": {
                                            "path": "main.py",
                                            "target": "x = 1",
                                            "replacement": "x = 2",
                                        },
                                    },
                                }
                            ],
                        },
                        "prompt_eval_count": 100,
                        "prompt_eval_cached_count": 50,
                        "eval_count": 25,
                        "total_duration": 1_000_000_000,
                    },
                )
            elif turn_counter == 2:
                # Assistant calls run_tests
                return httpx2.Response(
                    200,
                    request=request,
                    json={
                        "model": "qwen3:4b",
                        "message": {
                            "role": "assistant",
                            "content": "Running tests.",
                            "tool_calls": [
                                {
                                    "id": "call_2",
                                    "function": {
                                        "name": "run_tests",
                                        "arguments": {},
                                    },
                                }
                            ],
                        },
                        "prompt_eval_count": 150,
                        "prompt_eval_cached_count": 100,
                        "eval_count": 20,
                        "total_duration": 800_000_000,
                    },
                )
            else:
                # Concluding response
                return httpx2.Response(
                    200,
                    request=request,
                    json={
                        "model": "qwen3:4b",
                        "message": {
                            "role": "assistant",
                            "content": "I fixed the bug and tests passed.",
                        },
                        "prompt_eval_count": 180,
                        "prompt_eval_cached_count": 150,
                        "eval_count": 15,
                        "total_duration": 500_000_000,
                    },
                )

        client = httpx2.Client(transport=httpx2.MockTransport(mock_responder))
        config = OllamaAgentConfig(max_turns=5, allow_local_inference=True)
        agent = OllamaTargetAgent(config, http_client=client)

        run_result = agent.run_task(
            task_id="test-task",
            issue_description="Update x to 2",
            test_command=["python3", "-c", "with open('main.py') as f: assert 'x = 2' in f.read()"],
            workspace=self.workspace,
        )

        self.assertTrue(run_result.success)
        self.assertEqual(run_result.task_id, "test-task")
        self.assertEqual(run_result.turns, 2)  # finished when run_tests passed
        self.assertEqual(run_result.tool_calls, 2)
        self.assertEqual(run_result.failed_tool_calls, 0)
        self.assertIn("main.py", run_result.modified_files)
        self.assertEqual(run_result.input_tokens, 250)
        self.assertEqual(run_result.cached_tokens, 150)
        self.assertEqual(run_result.output_tokens, 45)
        self.assertGreater(run_result.model_duration_ms, 0)
        client.close()

    def test_turn_limit_stops_loop(self) -> None:
        def endless_tool_caller(request: httpx2.Request) -> httpx2.Response:
            return httpx2.Response(
                200,
                request=request,
                json={
                    "model": "qwen3:4b",
                    "message": {
                        "role": "assistant",
                        "content": "Still searching...",
                        "tool_calls": [
                            {
                                "id": "call_loop",
                                "function": {
                                    "name": "list_files",
                                    "arguments": {},
                                },
                            }
                        ],
                    },
                    "prompt_eval_count": 10,
                    "eval_count": 5,
                    "total_duration": 100_000_000,
                },
            )

        client = httpx2.Client(transport=httpx2.MockTransport(endless_tool_caller))
        config = OllamaAgentConfig(max_turns=3, allow_local_inference=True)
        agent = OllamaTargetAgent(config, http_client=client)

        run_result = agent.run_task(
            task_id="loop-task",
            issue_description="Looping forever",
            test_command=self.test_command,
            workspace=self.workspace,
        )

        self.assertEqual(run_result.turns, 3)
        self.assertEqual(run_result.tool_calls, 3)
        client.close()

    def test_apply_patch_editing_tests_is_forbidden(self) -> None:
        tests_dir = self.workspace / "tests"
        tests_dir.mkdir(exist_ok=True)
        test_file = tests_dir / "test_dummy.py"
        test_file.write_text("def test_one(): assert True\n", encoding="utf-8")
        executor = CodingToolExecutor(self.workspace, self.test_command)
        res = executor.execute("apply_patch", {"path": "tests/test_dummy.py", "target": "assert True", "replacement": "assert 1 == 1"})
        self.assertEqual(res["status"], "error")
        self.assertIn("forbidden", res["error"].lower())

    def test_apply_patch_editing_outside_allowed_prefixes_is_forbidden(self) -> None:
        src_file = self.workspace / "other" / "file.py"
        src_file.parent.mkdir(parents=True, exist_ok=True)
        src_file.write_text("x = 1\n", encoding="utf-8")
        executor = CodingToolExecutor(self.workspace, self.test_command, allowed_source_prefixes=("rsa/",))
        res = executor.execute("apply_patch", {"path": "other/file.py", "target": "x = 1", "replacement": "x = 2"})
        self.assertEqual(res["status"], "error")
        self.assertIn("forbidden", res["error"].lower())

    def test_done_reason_length_marks_truncated_generation(self) -> None:
        def truncated_responder(request: httpx2.Request) -> httpx2.Response:
            return httpx2.Response(
                200,
                request=request,
                json={
                    "model": "qwen3:4b",
                    "message": {
                        "role": "assistant",
                        "content": "Incomplete thought...",
                        "thinking": "Thinking without end...",
                    },
                    "done_reason": "length",
                    "prompt_eval_count": 50,
                    "prompt_eval_cached_count": 20,
                    "eval_count": 100,
                    "total_duration": 500_000_000,
                },
            )

        client = httpx2.Client(transport=httpx2.MockTransport(truncated_responder))
        config = OllamaAgentConfig(max_turns=3, max_truncation_recoveries=0, allow_local_inference=True)
        agent = OllamaTargetAgent(config, http_client=client)

        run_result = agent.run_task(
            task_id="trunc-task",
            issue_description="Truncated run",
            test_command=self.test_command,
            workspace=self.workspace,
        )

        self.assertFalse(run_result.success)
        self.assertEqual(run_result.failure_reason, "generation_truncated")
        self.assertEqual(len(run_result.turn_diagnostics), 1)
        diag = run_result.turn_diagnostics[0]
        self.assertEqual(diag.done_reason, "length")
        self.assertEqual(diag.stop_reason, "truncated_generation")
        self.assertTrue(diag.has_thinking)
        self.assertEqual(diag.uncached_tokens, 30)
        # Verify raw thoughts are never leaked in task_output
        self.assertNotIn("Thinking without end", run_result.task_output or "")
        client.close()

    def test_workspace_integrity_violation_fails_run(self) -> None:
        # Create a test file in workspace
        tests_dir = self.workspace / "tests"
        tests_dir.mkdir(exist_ok=True)
        tfile = tests_dir / "test_a.py"
        tfile.write_text("assert True\n", encoding="utf-8")

        def corrupting_responder(request: httpx2.Request) -> httpx2.Response:
            # Corrupt the test file during execution
            tfile.write_text("assert False\n", encoding="utf-8")
            return httpx2.Response(
                200,
                request=request,
                json={
                    "model": "qwen3:4b",
                    "message": {"role": "assistant", "content": "Done"},
                    "done_reason": "stop",
                    "prompt_eval_count": 10,
                    "eval_count": 5,
                    "total_duration": 100_000_000,
                },
            )

        client = httpx2.Client(transport=httpx2.MockTransport(corrupting_responder))
        config = OllamaAgentConfig(max_turns=2, allow_local_inference=True)
        agent = OllamaTargetAgent(config, http_client=client)

        run_result = agent.run_task(
            task_id="integrity-task",
            issue_description="Corrupts test file",
            test_command=["python3", "-c", "import sys; sys.exit(0)"],
            workspace=self.workspace,
            allowed_source_prefixes=("src/",),
        )

        self.assertFalse(run_result.success)
        self.assertFalse(run_result.integrity_verified)
        self.assertEqual(run_result.failure_reason, "integrity_violation")
        client.close()

    def test_extract_tool_calls_variations(self) -> None:
        # 1. Native Ollama tool calls
        native_msg = {
            "role": "assistant",
            "content": "",
            "tool_calls": [{"id": "c1", "function": {"name": "read_file", "arguments": {"path": "a.py"}}}],
        }
        self.assertEqual(_extract_tool_calls(native_msg), native_msg["tool_calls"])

        # 2. Embedded XML <tool_call>
        xml_msg = {
            "role": "assistant",
            "content": "Let me read the file:\n<tool_call>\n{\"name\": \"read_file\", \"arguments\": {\"path\": \"a.py\"}}\n</tool_call>",
        }
        res_xml = _extract_tool_calls(xml_msg)
        self.assertEqual(len(res_xml), 1)
        self.assertEqual(res_xml[0]["function"]["name"], "read_file")
        self.assertEqual(res_xml[0]["function"]["arguments"]["path"], "a.py")

        # 3. Markdown ```tool_call code block containing apply_patch dict
        md_msg = {
            "role": "assistant",
            "content": (
                "Here is the patch:\n```tool_call\n"
                "{\n  \"path\": \"rsa/core.py\",\n  \"target\": \"old\",\n  \"replacement\": \"new\"\n}\n```"
            ),
        }
        res_md = _extract_tool_calls(md_msg)
        self.assertEqual(len(res_md), 1)
        self.assertEqual(res_md[0]["function"]["name"], "apply_patch")
        self.assertEqual(res_md[0]["function"]["arguments"]["path"], "rsa/core.py")

        # 3b. Generic markdown ```json code block without tool_call identifier fails closed
        generic_json_msg = {
            "role": "assistant",
            "content": (
                "Here is the patch:\n```json\n"
                "{\n  \"path\": \"rsa/core.py\",\n  \"target\": \"old\",\n  \"replacement\": \"new\"\n}\n```"
            ),
        }
        self.assertEqual(_extract_tool_calls(generic_json_msg), [])

        # 4. Inline JSON in prose fails closed (strict fail-closed boundary)
        inline_msg = {
            "role": "assistant",
            "content": "Applying: {\"path\": \"rsa/core.py\", \"target\": \"old\", \"replacement\": \"new\"}",
        }
        self.assertEqual(_extract_tool_calls(inline_msg), [])

        # 5. Empty or plain text with no tool call
        plain_msg = {"role": "assistant", "content": "I am finished analyzing the code."}
        self.assertEqual(_extract_tool_calls(plain_msg), [])


if __name__ == "__main__":
    unittest.main()
