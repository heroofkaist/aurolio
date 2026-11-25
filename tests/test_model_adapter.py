"""Unit and contract tests for model-agnostic adapter infrastructure (Stage 9A).

Tests cover:
- ModelSpec specification, resolution, and immutability
- OllamaAgentConfig factory construction from ModelSpec
- CodingAgentModelAdapter runtime verification (presence, provider version, pinned digest)
- Deterministic multi-turn tool calling with stronger model profiles (e.g. qwen2.5-coder:7b)
- Diagnostic failure_reason separation (edit_rejected, tests_failed, turn_limit_reached, no_repair_submitted)
- Protocol prompt and schema validation for Stage 9A
"""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

import httpx2

from tokenpilot.benchmark.protocol import (
    create_stage9a1_stronger_model_baseline_protocol,
    create_stage9a_stronger_model_baseline_protocol,
    create_stage9b_navigation_cost_pilot_protocol,
)
from tokenpilot.ollama_agent import (
    KNOWN_MODEL_SPECS,
    CodingAgentModelAdapter,
    ModelDigestMismatchError,
    ModelNotInstalledError,
    ModelResponse,
    ModelRuntimeError,
    ModelSpec,
    OllamaAgentConfig,
    OllamaTargetAgent,
    ProtocolToolPromptMismatchError,
    _extract_tool_calls,
    resolve_model_spec,
    validate_arm_prompt_consistency,
)


class TestModelSpecAndRegistry(unittest.TestCase):
    """Test ModelSpec resolution, registry lookups, and immutability."""

    def test_known_model_specs_registered(self) -> None:
        """Verify standard known models are registered with reasonable defaults."""
        for m_id in ("qwen3:4b", "qwen2.5-coder:7b", "qwen2.5-coder:14b", "qwen3-coder:30b"):
            self.assertIn(m_id, KNOWN_MODEL_SPECS)
            spec = KNOWN_MODEL_SPECS[m_id]
            self.assertEqual(spec.model_id, m_id)
            self.assertTrue(spec.family)
            self.assertGreaterEqual(spec.context_window, 8192)
            self.assertGreater(spec.recommended_min_memory_gb, 0.0)

    def test_resolve_model_spec_known(self) -> None:
        spec = resolve_model_spec("qwen2.5-coder:7b")
        self.assertEqual(spec.model_id, "qwen2.5-coder:7b")
        self.assertEqual(spec.family, "qwen2.5-coder")
        self.assertEqual(spec.context_window, 16384)

    def test_resolve_model_spec_dynamic_custom(self) -> None:
        """Custom/unknown models resolve dynamically without hardcoded crashes."""
        spec = resolve_model_spec("deepseek-coder:6.7b")
        self.assertEqual(spec.model_id, "deepseek-coder:6.7b")
        self.assertEqual(spec.family, "deepseek-coder")
        self.assertEqual(spec.tool_call_interface, "native_ollama")

    def test_resolve_model_spec_passthrough(self) -> None:
        spec = ModelSpec(
            model_id="custom:1b",
            family="custom",
            context_window=4096,
        )
        resolved = resolve_model_spec(spec)
        self.assertIs(resolved, spec)

    def test_model_spec_immutability_and_serialization(self) -> None:
        spec = resolve_model_spec("qwen2.5-coder:7b")
        with self.assertRaises(AttributeError):
            spec.model_id = "other"  # type: ignore[misc]

        d = spec.to_dict()
        self.assertEqual(d["model_id"], "qwen2.5-coder:7b")
        self.assertEqual(d["family"], "qwen2.5-coder")
        self.assertEqual(d["context_window"], 16384)

    def test_config_from_model_spec_factory(self) -> None:
        spec = resolve_model_spec("qwen2.5-coder:7b")
        config = OllamaAgentConfig.from_model_spec(
            spec,
            allow_local_inference=True,
            timeout_seconds=90.0,
        )
        self.assertEqual(config.model, "qwen2.5-coder:7b")
        self.assertEqual(config.max_tokens, 4096)
        self.assertEqual(config.temperature, 0.0)
        self.assertTrue(config.allow_local_inference)
        self.assertEqual(config.timeout_seconds, 90.0)
        self.assertIs(config.model_spec, spec)


class TestModelAdapterRuntimeVerification(unittest.TestCase):
    """Test runtime provider version, model presence, and pinned digest verification."""

    def test_offline_mode_skips_network_checks(self) -> None:
        config = OllamaAgentConfig(model="qwen2.5-coder:7b", allow_local_inference=False)
        adapter = CodingAgentModelAdapter(config)
        res = adapter.verify_runtime_environment()
        self.assertTrue(res["verified"])
        self.assertEqual(res["mode"], "mock_or_offline")
        adapter.close()

    def test_verify_runtime_environment_detects_missing_model(self) -> None:
        def tags_handler(request: httpx2.Request) -> httpx2.Response:
            if request.url.path == "/api/version":
                return httpx2.Response(200, json={"version": "0.40.16"})
            if request.url.path == "/api/tags":
                return httpx2.Response(200, json={"models": [{"name": "qwen3:4b", "digest": "359d7dd4bcda"}]})
            return httpx2.Response(404)

        client = httpx2.Client(
            base_url="http://127.0.0.1:11434",
            transport=httpx2.MockTransport(tags_handler),
        )
        config = OllamaAgentConfig(
            model="qwen2.5-coder:7b",
            allow_local_inference=True,
        )
        adapter = CodingAgentModelAdapter(config, http_client=client)
        with self.assertRaises(ModelNotInstalledError) as ctx:
            adapter.verify_runtime_environment()
        self.assertIn("qwen2.5-coder:7b", str(ctx.exception))
        self.assertIn("ollama pull", str(ctx.exception))
        client.close()

    def test_verify_runtime_environment_pinned_digest_match(self) -> None:
        def tags_handler(request: httpx2.Request) -> httpx2.Response:
            if request.url.path == "/api/version":
                return httpx2.Response(200, json={"version": "0.40.16"})
            if request.url.path == "/api/tags":
                return httpx2.Response(200, json={"models": [{"name": "qwen2.5-coder:7b", "digest": "sha256:abc123456789"}]})
            return httpx2.Response(404)

        client = httpx2.Client(
            base_url="http://127.0.0.1:11434",
            transport=httpx2.MockTransport(tags_handler),
        )
        config = OllamaAgentConfig(
            model="qwen2.5-coder:7b",
            pinned_digest="abc123456789",
            allow_local_inference=True,
        )
        adapter = CodingAgentModelAdapter(config, http_client=client)
        res = adapter.verify_runtime_environment()
        self.assertTrue(res["verified"])
        self.assertEqual(res["runtime_version"], "0.40.16")
        self.assertEqual(res["digest"], "sha256:abc123456789")
        client.close()

    def test_verify_runtime_environment_pinned_digest_mismatch(self) -> None:
        def tags_handler(request: httpx2.Request) -> httpx2.Response:
            if request.url.path == "/api/version":
                return httpx2.Response(200, json={"version": "0.40.16"})
            if request.url.path == "/api/tags":
                return httpx2.Response(200, json={"models": [{"name": "qwen2.5-coder:7b", "digest": "sha256:different999"}]})
            return httpx2.Response(404)

        client = httpx2.Client(
            base_url="http://127.0.0.1:11434",
            transport=httpx2.MockTransport(tags_handler),
        )
        config = OllamaAgentConfig(
            model="qwen2.5-coder:7b",
            pinned_digest="abc123456789",
            allow_local_inference=True,
        )
        adapter = CodingAgentModelAdapter(config, http_client=client)
        with self.assertRaises(ModelDigestMismatchError) as ctx:
            adapter.verify_runtime_environment()
        self.assertIn("digest mismatch", str(ctx.exception))
        client.close()

    def test_adapter_chat_telemetry_and_tool_decoding(self) -> None:
        def chat_handler(request: httpx2.Request) -> httpx2.Response:
            body = json.loads(request.read().decode("utf-8"))
            self.assertEqual(body["model"], "qwen2.5-coder:7b")
            self.assertEqual(body["options"]["temperature"], 0.0)
            return httpx2.Response(
                200,
                json={
                    "model": "qwen2.5-coder:7b",
                    "message": {
                        "role": "assistant",
                        "content": "Reading file",
                        "tool_calls": [
                            {
                                "id": "tc1",
                                "function": {
                                    "name": "read_file",
                                    "arguments": {"path": "rsa/core.py"},
                                },
                            }
                        ],
                    },
                    "prompt_eval_count": 120,
                    "prompt_eval_cached_count": 20,
                    "eval_count": 35,
                    "total_duration": 50_000_000,
                    "done_reason": "stop",
                },
            )

        client = httpx2.Client(
            base_url="http://127.0.0.1:11434",
            transport=httpx2.MockTransport(chat_handler),
        )
        config = OllamaAgentConfig(model="qwen2.5-coder:7b")
        adapter = CodingAgentModelAdapter(config, http_client=client)
        resp = adapter.chat(
            messages=[{"role": "user", "content": "Fix bug"}],
            tools=[{"type": "function", "function": {"name": "read_file"}}],
            timeout_seconds=30.0,
        )
        self.assertIsInstance(resp, ModelResponse)
        self.assertEqual(resp.prompt_tokens, 120)
        self.assertEqual(resp.cached_tokens, 20)
        self.assertEqual(resp.uncached_tokens, 100)
        self.assertEqual(resp.output_tokens, 35)
        self.assertEqual(resp.model_duration_ms, 50.0)
        self.assertEqual(len(resp.tool_calls), 1)
        self.assertEqual(resp.tool_calls[0]["function"]["name"], "read_file")
        self.assertEqual(resp.tool_calls[0]["origin"], "native_ollama")
        client.close()

    def test_adapter_chat_non_200_raises_model_runtime_error(self) -> None:
        client = httpx2.Client(
            base_url="http://127.0.0.1:11434",
            transport=httpx2.MockTransport(
                lambda req: httpx2.Response(500, text="Internal Ollama Crash")
            ),
        )
        config = OllamaAgentConfig(model="qwen2.5-coder:7b")
        adapter = CodingAgentModelAdapter(config, http_client=client)
        with self.assertRaises(ModelRuntimeError) as ctx:
            adapter.chat([], [], 10.0)
        self.assertIn("HTTP status 500", str(ctx.exception))
        client.close()


class TestStrongerModelAgentMultiTurnReliability(unittest.TestCase):
    """Test deterministic multi-turn agent execution with stronger model config."""

    def setUp(self) -> None:
        self.tmp_dir = tempfile.TemporaryDirectory()
        self.workspace = Path(self.tmp_dir.name)
        (self.workspace / "rsa").mkdir()
        (self.workspace / "rsa" / "core.py").write_text(
            "def assert_int(var: int, name: str) -> None:\n"
            "    if isinstance(var, int):\n"
            "        return\n"
            '    raise TypeError("{} should be an integer".format(name))\n',
            encoding="utf-8",
        )
        (self.workspace / "tests").mkdir()
        (self.workspace / "tests" / "test_integers.py").write_text(
            "import unittest\n"
            "from rsa.core import assert_int\n\n"
            "class IntTest(unittest.TestCase):\n"
            "    def test_reject_bool(self):\n"
            "        with self.assertRaises(TypeError):\n"
            '            assert_int(True, "flag")\n',
            encoding="utf-8",
        )
        self.test_command = ["python3", "-m", "unittest", "tests.test_integers"]

    def tearDown(self) -> None:
        self.tmp_dir.cleanup()

    def test_stronger_model_full_repair_lifecycle_legacy_editing(self) -> None:
        """Simulate a deterministic 3-turn repair with qwen2.5-coder:7b."""
        turn_tracker = [0]

        def multi_turn_handler(request: httpx2.Request) -> httpx2.Response:
            turn_tracker[0] += 1
            cur_turn = turn_tracker[0]
            if cur_turn == 1:
                # Turn 1: read_file rsa/core.py
                return httpx2.Response(
                    200,
                    json={
                        "model": "qwen2.5-coder:7b",
                        "message": {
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
                        },
                        "prompt_eval_count": 150,
                        "eval_count": 25,
                    },
                )
            if cur_turn == 2:
                # Turn 2: apply_patch fixing bool rejection
                return httpx2.Response(
                    200,
                    json={
                        "model": "qwen2.5-coder:7b",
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
                                            "target": "    if isinstance(var, int):\n",
                                            "replacement": "    if isinstance(var, int) and not isinstance(var, bool):\n",
                                        },
                                    },
                                }
                            ],
                        },
                        "prompt_eval_count": 200,
                        "eval_count": 35,
                    },
                )
            # Turn 3: run_tests to verify
            return httpx2.Response(
                200,
                json={
                    "model": "qwen2.5-coder:7b",
                    "message": {
                        "role": "assistant",
                        "content": "",
                        "tool_calls": [
                            {
                                "id": "c3",
                                "function": {
                                    "name": "run_tests",
                                    "arguments": {},
                                },
                            }
                        ],
                    },
                    "prompt_eval_count": 250,
                    "eval_count": 20,
                },
            )

        client = httpx2.Client(
            base_url="http://127.0.0.1:11434",
            transport=httpx2.MockTransport(multi_turn_handler),
        )
        spec = resolve_model_spec("qwen2.5-coder:7b")
        config = OllamaAgentConfig.from_model_spec(
            spec,
            allow_local_inference=True,
            max_turns=5,
        )
        agent = OllamaTargetAgent(config, http_client=client)

        run = agent.run_task(
            task_id="rsa-assert-int-bool",
            issue_description="assert_int accepts bool because bool is subclass of int",
            test_command=self.test_command,
            workspace=self.workspace,
            target_file="rsa/core.py",
        )

        self.assertTrue(run.success)
        self.assertIsNone(run.failure_reason)
        self.assertEqual(run.model, "qwen2.5-coder:7b")
        self.assertEqual(run.turns, 3)
        self.assertEqual(run.tool_calls, 3)
        self.assertEqual(run.modified_files, ("rsa/core.py",))
        self.assertTrue(run.valid_patch_submitted)
        self.assertEqual(run.execution_phase, "TESTS_PASSED")

        # Verify actual file was modified correctly
        content = (self.workspace / "rsa" / "core.py").read_text(encoding="utf-8")
        self.assertIn("and not isinstance(var, bool)", content)

        agent.close()
        client.close()

    def test_diagnostic_separation_edit_rejected_on_unmodified_workspace(self) -> None:
        """Verify that a rejected patch on an unmodified workspace yields failure_reason='edit_rejected'."""
        def rejected_patch_handler(request: httpx2.Request) -> httpx2.Response:
            return httpx2.Response(
                200,
                json={
                    "model": "qwen2.5-coder:7b",
                    "message": {
                        "role": "assistant",
                        "content": "",
                        "tool_calls": [
                            {
                                "id": "c1",
                                "function": {
                                    "name": "apply_patch",
                                    "arguments": {
                                        "path": "rsa/core.py",
                                        "target": "def non_existent_target(): pass\n",
                                        "replacement": "def fixed(): pass\n",
                                    },
                                },
                            }
                        ],
                    },
                    "prompt_eval_count": 100,
                    "eval_count": 20,
                },
            )

        client = httpx2.Client(
            base_url="http://127.0.0.1:11434",
            transport=httpx2.MockTransport(rejected_patch_handler),
        )
        spec = resolve_model_spec("qwen2.5-coder:7b")
        config = OllamaAgentConfig.from_model_spec(
            spec,
            allow_local_inference=True,
            max_turns=1,
        )
        agent = OllamaTargetAgent(config, http_client=client)

        run = agent.run_task(
            task_id="rsa-assert-int-bool",
            issue_description="fix bool bug",
            test_command=self.test_command,
            workspace=self.workspace,
            target_file="rsa/core.py",
        )

        self.assertFalse(run.success)
        self.assertEqual(run.failure_reason, "edit_rejected")
        self.assertEqual(len(run.modified_files), 0)
        self.assertEqual(run.execution_phase, "PATCH_REJECTED")

        agent.close()
        client.close()

    def test_diagnostic_separation_tests_failed_when_modified_files_exist(self) -> None:
        """Verify that a modified workspace with non-passing test suite yields failure_reason='tests_failed'."""
        def bad_patch_handler(request: httpx2.Request) -> httpx2.Response:
            return httpx2.Response(
                200,
                json={
                    "model": "qwen2.5-coder:7b",
                    "message": {
                        "role": "assistant",
                        "content": "",
                        "tool_calls": [
                            {
                                "id": "c1",
                                "function": {
                                    "name": "apply_patch",
                                    "arguments": {
                                        "path": "rsa/core.py",
                                        "target": '    raise TypeError("{} should be an integer".format(name))\n',
                                        "replacement": '    raise ValueError("Wrong error type")\n',
                                    },
                                },
                            }
                        ],
                    },
                    "prompt_eval_count": 100,
                    "eval_count": 20,
                },
            )

        client = httpx2.Client(
            base_url="http://127.0.0.1:11434",
            transport=httpx2.MockTransport(bad_patch_handler),
        )
        spec = resolve_model_spec("qwen2.5-coder:7b")
        config = OllamaAgentConfig.from_model_spec(
            spec,
            allow_local_inference=True,
            max_turns=1,
        )
        agent = OllamaTargetAgent(config, http_client=client)

        run = agent.run_task(
            task_id="rsa-assert-int-bool",
            issue_description="fix bool bug",
            test_command=self.test_command,
            workspace=self.workspace,
            target_file="rsa/core.py",
        )

        self.assertFalse(run.success)
        self.assertEqual(run.failure_reason, "tests_failed")
        self.assertEqual(run.modified_files, ("rsa/core.py",))
        self.assertEqual(run.execution_phase, "PATCH_APPLIED")

        agent.close()
        client.close()

    def test_diagnostic_separation_turn_limit_reached(self) -> None:
        """Verify that exhausting turn budget with only reads yields failure_reason='turn_limit_reached'."""
        def read_only_handler(request: httpx2.Request) -> httpx2.Response:
            return httpx2.Response(
                200,
                json={
                    "model": "qwen2.5-coder:7b",
                    "message": {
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
                    },
                    "prompt_eval_count": 100,
                    "eval_count": 20,
                },
            )

        client = httpx2.Client(
            base_url="http://127.0.0.1:11434",
            transport=httpx2.MockTransport(read_only_handler),
        )
        spec = resolve_model_spec("qwen2.5-coder:7b")
        config = OllamaAgentConfig.from_model_spec(
            spec,
            allow_local_inference=True,
            max_turns=1,
        )
        agent = OllamaTargetAgent(config, http_client=client)

        run = agent.run_task(
            task_id="rsa-assert-int-bool",
            issue_description="fix bool bug",
            test_command=self.test_command,
            workspace=self.workspace,
            target_file="rsa/core.py",
        )

        self.assertFalse(run.success)
        self.assertEqual(run.failure_reason, "turn_limit_reached")
        self.assertEqual(len(run.modified_files), 0)
        self.assertEqual(run.execution_phase, "INSPECTING")

        agent.close()
        client.close()


class TestStage9AProtocolAdherence(unittest.TestCase):
    """Test Stage 9A protocol generation, validation, and fail-closed arm integrity."""

    def test_stage9a_baseline_protocol_integrity(self) -> None:
        proto = create_stage9a_stronger_model_baseline_protocol()
        self.assertEqual(proto.runtime_config["model"], "qwen2.5-coder:7b")
        self.assertEqual(proto.conditions, ("baseline",))
        self.assertEqual(len(proto.tasks), 2)
        arm_prompts = proto.canonical_prompts.get("arm_prompts", {})
        self.assertTrue(arm_prompts)
        self.assertIn("baseline", arm_prompts)

        # Preflight validation must pass cleanly
        violations = proto.validate_prompt_integrity()
        self.assertEqual(violations, [])

    def test_stage9a_structured_v2_comparison_protocol_integrity(self) -> None:
        proto = create_stage9a_stronger_model_baseline_protocol(include_structured_v2=True)
        self.assertEqual(proto.conditions, ("baseline", "structured_v2_editing"))
        arm_prompts = proto.canonical_prompts.get("arm_prompts", {})
        self.assertIn("baseline", arm_prompts)
        self.assertIn("structured_v2_editing", arm_prompts)

        violations = proto.validate_prompt_integrity()
        self.assertEqual(violations, [])

    def test_stage9a1_baseline_protocol_integrity(self) -> None:
        proto = create_stage9a1_stronger_model_baseline_protocol()
        self.assertEqual(proto.runtime_config["model"], "qwen2.5-coder:7b")
        self.assertEqual(proto.runtime_config["max_turns"], 8)
        self.assertEqual(proto.runtime_config["timeout_seconds"], 180.0)
        self.assertEqual(
            proto.model_digest,
            "dae161e27b0e90dd1856c8bb3209201fd6736d8eb66298e75ed87571486f4364",
        )
        self.assertEqual(proto.conditions, ("baseline",))
        self.assertEqual(len(proto.tasks), 2)
        violations = proto.validate_prompt_integrity()
        self.assertEqual(violations, [])

    def test_stage9b_navigation_cost_pilot_protocol_integrity(self) -> None:
        proto = create_stage9b_navigation_cost_pilot_protocol()
        self.assertEqual(proto.runtime_config["model"], "qwen2.5-coder:7b")
        self.assertEqual(proto.runtime_config["max_turns"], 8)
        self.assertEqual(proto.runtime_config["timeout_seconds"], 180.0)
        self.assertEqual(
            proto.model_digest,
            "dae161e27b0e90dd1856c8bb3209201fd6736d8eb66298e75ed87571486f4364",
        )
        self.assertEqual(
            proto.conditions,
            ("baseline", "passive_static", "active_static", "prompt_control", "search_first_control"),
        )
        self.assertEqual(len(proto.tasks), 2)
        self.assertEqual(proto.budgets["total_attempts"], 10)
        self.assertEqual(proto.budgets["max_total_turns"], 80)
        self.assertEqual(proto.budgets["max_total_tokens"], 250_000)
        self.assertEqual(proto.budgets["max_total_wall_clock_seconds"], 2700.0)
        self.assertEqual(proto.budgets["max_estimated_compute_usd"], "1.000000")
        arm_prompts = proto.canonical_prompts.get("arm_prompts", {})
        self.assertEqual(len(arm_prompts), 5)
        self.assertIn("search_first_control", arm_prompts)
        violations = proto.validate_prompt_integrity()
        self.assertEqual(violations, [])
        test_violations = proto.validate_test_integrity()
        self.assertEqual(test_violations, [])

    def test_unadorned_json_tool_call_extraction_content_json_origin(self) -> None:
        """Verify unadorned JSON tool call from qwen2.5-coder:7b extracts with content_json origin."""
        msg = {
            "role": "assistant",
            "content": '{"name": "read_file", "arguments": {"path": "rsa/transform.py"}}',
        }
        extracted = _extract_tool_calls(msg, include_origin=True)
        self.assertEqual(len(extracted), 1)
        self.assertEqual(extracted[0]["function"]["name"], "read_file")
        self.assertEqual(extracted[0]["function"]["arguments"]["path"], "rsa/transform.py")
        self.assertEqual(extracted[0]["origin"], "content_json")

    def test_tool_call_three_tier_origins_distinguished(self) -> None:
        """Verify native_ollama, content_json, and text_envelope origins are strictly distinguished."""
        # 1. Native Ollama (from message.tool_calls)
        native_msg = {
            "role": "assistant",
            "content": "",
            "tool_calls": [
                {
                    "id": "tc-native-1",
                    "function": {"name": "read_file", "arguments": {"path": "rsa/core.py"}},
                }
            ],
        }
        res_native = _extract_tool_calls(native_msg, include_origin=True)
        self.assertEqual(len(res_native), 1)
        self.assertEqual(res_native[0]["origin"], "native_ollama")

        # 2. Content JSON (unadorned JSON in message.content)
        content_json_msg = {
            "role": "assistant",
            "content": '{"name": "read_file", "arguments": {"path": "rsa/core.py"}}',
        }
        res_content_json = _extract_tool_calls(content_json_msg, include_origin=True)
        self.assertEqual(len(res_content_json), 1)
        self.assertEqual(res_content_json[0]["origin"], "content_json")

        # 3. Text Envelope (XML tags or markdown fence in message.content)
        tag_msg = {
            "role": "assistant",
            "content": '<tool_call>\n{"name": "read_file", "arguments": {"path": "rsa/core.py"}}\n</tool_call>',
        }
        res_tag = _extract_tool_calls(tag_msg, include_origin=True)
        self.assertEqual(len(res_tag), 1)
        self.assertEqual(res_tag[0]["origin"], "text_envelope")

        fence_msg = {
            "role": "assistant",
            "content": '```tool_call\n{"name": "read_file", "arguments": {"path": "rsa/core.py"}}\n```',
        }
        res_fence = _extract_tool_calls(fence_msg, include_origin=True)
        self.assertEqual(len(res_fence), 1)
        self.assertEqual(res_fence[0]["origin"], "text_envelope")

    def test_qwen25_coder_digest_pinned_in_known_specs(self) -> None:
        spec = KNOWN_MODEL_SPECS["qwen2.5-coder:7b"]
        self.assertEqual(
            spec.digest,
            "dae161e27b0e90dd1856c8bb3209201fd6736d8eb66298e75ed87571486f4364",
        )

    def test_validate_arm_prompt_consistency_rejects_missing_tool_in_stage9a(self) -> None:
        """Verify that arm prompt referencing replace_lines_v2 when only apply_patch is advertised fails closed."""
        legacy_tools = [{"type": "function", "function": {"name": "apply_patch"}}]
        with self.assertRaises(ProtocolToolPromptMismatchError):
            validate_arm_prompt_consistency(
                "baseline",
                legacy_tools,
                sys_prompt="Fix with replace_lines_v2.",
                user_prompt="Please inspect and fix.",
            )


if __name__ == "__main__":
    unittest.main()
