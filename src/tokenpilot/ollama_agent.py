"""Real local coding-agent adapter using Ollama multi-turn tool calling."""
from __future__ import annotations

import ast
import hashlib
import json
import logging
import os
import re
import shutil
import subprocess
import tempfile
import time
import uuid
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from datetime import UTC, datetime
from decimal import Decimal
from pathlib import Path
from typing import Any, Self
from urllib.parse import urlparse

import httpx2

from aurolio.edit_guard import EDIT_GUARD_VERSION, guard_python_edit
from aurolio.reliability import (
    ARGUMENT_ALIASES,
    RELIABILITY_VERSION,
    ToolCallGuard,
    canonical_tool_name,
    coding_tool_specs,
)
from aurolio.stopping import STOP_POLICY_VERSION, AttemptMonitor, StopPolicy, stop_policy_v2
from aurolio.test_feedback import FEEDBACK_VERSION, build_test_feedback

from .optimization.adaptive_navigation import AdaptiveNavigationGate
from .sandbox import sandbox_prefix, untrusted_python_command
from .tools import ToolEvent, _arguments_sha256

logger = logging.getLogger(__name__)

LOCAL_HOSTS = frozenset({"127.0.0.1", "localhost", "::1"})


@dataclass(frozen=True)
class FileReadReference:
    """Session-scoped reference to a read file snapshot."""

    file_ref: str
    rel_path: str
    file_sha256: str
    total_lines: int
    read_version: int
    session_id: str
    timestamp_iso: str


class ProtocolToolPromptMismatchError(ValueError):
    """Raised when an arm's prompt references a tool absent from its advertised tool schema."""



CODING_TOOL_SCHEMAS = (
    {
        "type": "function",
        "function": {
            "name": "list_files",
            "description": "List repository files and directories relative to the workspace root.",
            "parameters": {
                "type": "object",
                "properties": {
                    "directory": {
                        "type": "string",
                        "description": "Relative directory path to list (default: '.')",
                    }
                },
                "additionalProperties": False,
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "search_code",
            "description": "Search for a keyword, substring, or regex in repository files.",
            "parameters": {
                "type": "object",
                "properties": {
                    "query": {
                        "type": "string",
                        "description": "Text or regex pattern to search for.",
                    },
                    "path": {
                        "type": "string",
                        "description": "Optional relative path or directory to limit search (default: '.').",
                    },
                },
                "required": ["query"],
                "additionalProperties": False,
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "read_file",
            "description": "Read contents of a source file in the repository.",
            "parameters": {
                "type": "object",
                "properties": {
                    "path": {
                        "type": "string",
                        "description": "Relative path of the file to read.",
                    },
                    "start_line": {
                        "type": "integer",
                        "description": "Optional 1-based start line number to read from.",
                    },
                    "end_line": {
                        "type": "integer",
                        "description": "Optional 1-based end line number to read to.",
                    },
                    "structured": {
                        "type": "boolean",
                        "description": "Optional flag to return structured output including numbered_lines and file_sha256 digest.",
                    },
                },
                "required": ["path"],
                "additionalProperties": False,
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "apply_patch",
            "description": "Apply a validated search-and-replace edit to an existing file.",
            "parameters": {
                "type": "object",
                "properties": {
                    "path": {
                        "type": "string",
                        "description": "Relative path of the file to modify.",
                    },
                    "target": {
                        "type": "string",
                        "description": "The exact existing text block to be replaced.",
                    },
                    "replacement": {
                        "type": "string",
                        "description": "The new replacement text to insert.",
                    },
                    "start_line": {
                        "type": "integer",
                        "description": "Optional 1-based start line number for anchored replacement.",
                    },
                    "end_line": {
                        "type": "integer",
                        "description": "Optional 1-based end line number for anchored replacement.",
                    },
                    "expected_file_hash": {
                        "type": "string",
                        "description": "Optional SHA-256 hash or prefix of file before patching to prevent stale edits.",
                    },
                },
                "required": ["path", "target", "replacement"],
                "additionalProperties": False,
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "replace_lines",
            "description": "Replace a 1-based inclusive line range in a file with replacement text. Requires exact 64-character SHA-256 digest of the file from read_file.",
            "parameters": {
                "type": "object",
                "properties": {
                    "path": {
                        "type": "string",
                        "description": "Relative path of the source file to modify.",
                    },
                    "start_line": {
                        "type": "integer",
                        "description": "1-based inclusive start line number to replace.",
                    },
                    "end_line": {
                        "type": "integer",
                        "description": "1-based inclusive end line number to replace.",
                    },
                    "replacement": {
                        "type": "string",
                        "description": "New replacement source code lines to insert.",
                    },
                    "expected_file_sha256": {
                        "type": "string",
                        "description": "Exact 64-character SHA-256 hex digest of the file before editing (obtained from read_file).",
                    },
                },
                "required": ["path", "start_line", "end_line", "replacement", "expected_file_sha256"],
                "additionalProperties": False,
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "replace_lines_v2",
            "description": "Replace a 1-based inclusive line range in a file with replacement text. Requires session-scoped file_ref from read_file. Verifies current file content against snapshot before modifying.",
            "parameters": {
                "type": "object",
                "properties": {
                    "path": {
                        "type": "string",
                        "description": "Relative path of the source file to modify.",
                    },
                    "start_line": {
                        "type": "integer",
                        "description": "1-based inclusive start line number to replace.",
                    },
                    "end_line": {
                        "type": "integer",
                        "description": "1-based inclusive end line number to replace.",
                    },
                    "replacement": {
                        "type": "string",
                        "description": "New replacement source code lines to insert.",
                    },
                    "file_ref": {
                        "type": "string",
                        "description": "Session-scoped file reference returned by read_file (e.g. 'fref-0001-a1b2c3d4').",
                    },
                },
                "required": ["path", "start_line", "end_line", "replacement", "file_ref"],
                "additionalProperties": False,
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "run_tests",
            "description": "Run the task's allowlisted test suite in the isolated workspace.",
            "parameters": {
                "type": "object",
                "properties": {},
                "additionalProperties": False,
            },
        },
    },
)

CODING_AGENT_SYSTEM_PROMPT_V1 = (
    "You are an automated Python software repair agent fixing bugs in a repository.\n"
    "You must interact with the codebase exclusively through tool calls.\n\n"
    "Workflow:\n"
    "1. Discover the relevant file using search_code, list_files, or repository navigation guides if present, then inspect with read_file.\n"
    "2. Locate the bug and call apply_patch with exact unique target and replacement strings.\n"
    "3. Call run_tests to verify the fix passes.\n"
    "4. When tests pass, summarize the solution.\n\n"
    "Rules:\n"
    "- Always invoke a tool in every turn until tests pass.\n"
    "- In apply_patch, the target must be an exact unique line or code block from the file.\n"
    "- In Python, bool is a subclass of int. To reject bool instances in type validation, check: 'and not isinstance(var, bool)'.\n"
    "- Keep internal reasoning concise (under 50 words). Immediately output the tool call."
)

RELIABLE_CODING_AGENT_SYSTEM_PROMPT = (
    "You are an automated Python software repair agent fixing bugs in a repository.\n"
    "You must interact with the codebase exclusively through tool calls.\n\n"
    "Mandatory Execution Sequence:\n"
    "1. Inspect files with read_file (or CATALOG.md if available).\n"
    "2. Apply fix with apply_patch using exact unique target and replacement text.\n"
    "3. Verify fix by calling run_tests.\n\n"
    "Tool Call Discipline:\n"
    "- In every turn, output ONLY the tool call. Do NOT output explanations, conversational prose, or lengthy thoughts.\n"
    "- In apply_patch, target must be exact verbatim text from the file.\n"
    "- Immediately invoke run_tests after apply_patch."
)

STAGE7_4_CODING_AGENT_SYSTEM_PROMPT = (
    "You are an automated Python software repair agent fixing bugs in a repository.\n"
    "You must interact with the codebase exclusively through tool calls.\n\n"
    "Mandatory Execution Sequence:\n"
    "1. Inspect files with read_file.\n"
    "2. Apply fix with apply_patch using exact unique target and replacement text.\n"
    "3. Verify fix by calling run_tests.\n\n"
    "Tool Call Discipline:\n"
    "- In every turn, output ONLY the tool call. Do NOT output explanations, conversational prose, or lengthy thoughts.\n"
    "- In apply_patch, target must be exact verbatim text from the file.\n"
    "- Immediately invoke run_tests after apply_patch."
)

STAGE7_5_CODING_AGENT_SYSTEM_PROMPT = (
    "You are an automated Python software repair agent fixing bugs in a repository.\n"
    "You must interact with the codebase exclusively through tool calls.\n\n"
    "Mandatory Execution Sequence:\n"
    "1. Inspect files with read_file.\n"
    "2. Apply fix with apply_patch using exact unique target and replacement text.\n"
    "3. Verify fix by calling run_tests.\n\n"
    "Tool Call Discipline:\n"
    "- Keep internal thoughts concise (under 50 words). Immediately output the tool call.\n"
    "- In every turn, output ONLY the tool call in <tool_call> tags:\n"
    "<tool_call>\n"
    '{"name": "<tool_name>", "arguments": { ... }}\n'
    "</tool_call>\n"
    "- Do NOT output explanations, conversational prose, markdown code blocks, or raw python function calls.\n"
    "- In apply_patch, target must be exact verbatim text from the file.\n"
    "- Immediately invoke run_tests after apply_patch."
)

STAGE8B_CODING_AGENT_SYSTEM_PROMPT = (
    "You are an automated Python software repair agent fixing bugs in a repository.\n"
    "You must interact with the codebase exclusively through tool calls.\n\n"
    "Mandatory Execution Sequence:\n"
    "1. Inspect files with read_file.\n"
    "2. Apply fix with apply_patch using exact unique target and replacement text.\n"
    "3. Verify fix by calling run_tests.\n\n"
    "Tool Call Discipline:\n"
    "- Keep internal thoughts concise (under 50 words). Immediately output the tool call.\n"
    "- In every turn, output ONLY the tool call in <tool_call> tags:\n"
    "<tool_call>\n"
    '{"name": "<tool_name>", "arguments": { ... }}\n'
    "</tool_call>\n"
    "- Do NOT output explanations, conversational prose, markdown code blocks, or raw python function calls.\n"
    "- Invoke exactly ONE tool per turn. Do not call run_tests in the same turn as apply_patch.\n"
    "- In apply_patch, target must be exact verbatim text from the file (or specify start_line and end_line).\n"
    "- Invoke run_tests ONLY after apply_patch has successfully modified the code."
)

STAGE8B1_STRUCTURED_SYSTEM_PROMPT = (
    "You are an automated Python software repair agent fixing bugs in a repository.\n"
    "You must interact with the codebase exclusively through tool calls.\n\n"
    "Mandatory Execution Sequence:\n"
    "1. Inspect files with read_file (note exact line numbers and the file_sha256).\n"
    "2. Apply fix with replace_lines using start_line, end_line, replacement code, and expected_file_sha256.\n"
    "3. Verify fix by calling run_tests.\n\n"
    "Tool Call Discipline:\n"
    "- Keep internal thoughts concise (under 50 words). Immediately output the tool call.\n"
    "- In every turn, output ONLY the tool call in <tool_call> tags:\n"
    "<tool_call>\n"
    '{"name": "<tool_name>", "arguments": { ... }}\n'
    "</tool_call>\n"
    "- Do NOT output explanations, conversational prose, markdown code blocks, or raw python function calls.\n"
    "- Invoke exactly ONE tool per turn. Do not call run_tests in the same turn as replace_lines.\n"
    "- In replace_lines, specify exact 1-based start_line and end_line, replacement text, and expected_file_sha256 from read_file.\n"
    "- Invoke run_tests ONLY after replace_lines has successfully modified the code."
)

STAGE8B1_LEGACY_SYSTEM_PROMPT = STAGE8B_CODING_AGENT_SYSTEM_PROMPT

CODING_AGENT_SYSTEM_PROMPT = RELIABLE_CODING_AGENT_SYSTEM_PROMPT

BASELINE_USER_PROMPT_TEMPLATE = (
    "Bug Report for Task {task_id}:\n"
    "{issue_description}\n\n"
    "Failing Test Command:\n{test_command}\n\n"
    "Please inspect the codebase with read_file, fix the bug with apply_patch, and verify by running tests."
)

ACTIVE_STATIC_USER_PROMPT_TEMPLATE = (
    "Bug Report for Task {task_id}:\n"
    "{issue_description}\n\n"
    "Failing Test Command:\n{test_command}\n\n"
    "A repository navigation catalog is available at CATALOG.md. "
    "Please inspect CATALOG.md with read_file, fix the bug with apply_patch, and verify by running tests."
)

PROMPT_CONTROL_USER_PROMPT_TEMPLATE = (
    "Bug Report for Task {task_id}:\n"
    "{issue_description}\n\n"
    "Failing Test Command:\n{test_command}\n\n"
    "Careful repository navigation and structural inspection are recommended. "
    "Please inspect the codebase with read_file, fix the bug with apply_patch, and verify by running tests."
)

STAGE8B_USER_PROMPT_TEMPLATE = (
    "Bug Report for Task {task_id}:\n"
    "{issue_description}\n\n"
    "Please inspect the codebase with read_file, fix the bug with apply_patch, and verify by calling run_tests."
)

STAGE8B_ACTIVE_STATIC_USER_PROMPT_TEMPLATE = (
    "Bug Report for Task {task_id}:\n"
    "{issue_description}\n\n"
    "A repository navigation catalog is available at CATALOG.md. "
    "Please inspect CATALOG.md with read_file, fix the bug with apply_patch, and verify by calling run_tests."
)

STAGE8B_PROMPT_CONTROL_USER_PROMPT_TEMPLATE = (
    "Bug Report for Task {task_id}:\n"
    "{issue_description}\n\n"
    "Careful repository navigation and structural inspection are recommended. "
    "Please inspect the codebase with read_file, fix the bug with apply_patch, and verify by calling run_tests."
)

STAGE8B1_STRUCTURED_USER_PROMPT_TEMPLATE = (
    "Bug Report for Task {task_id}:\n"
    "{issue_description}\n\n"
    "Please inspect the codebase with read_file, fix the bug with replace_lines, and verify by calling run_tests."
)

STAGE8B1_LEGACY_USER_PROMPT_TEMPLATE = (
    "Bug Report for Task {task_id}:\n"
    "{issue_description}\n\n"
    "Please inspect the codebase with read_file, fix the bug with apply_patch, and verify by calling run_tests."
)

STAGE8B2_LEGACY_SYSTEM_PROMPT = (
    "You are an automated Python software repair agent fixing bugs in a repository.\n"
    "You must interact with the codebase exclusively through tool calls.\n\n"
    "Mandatory Execution Sequence:\n"
    "1. Inspect files with read_file or search_code.\n"
    "2. Apply fix with apply_patch specifying path, target text block, and replacement text.\n"
    "3. Verify fix by calling run_tests.\n\n"
    "Tool Call Discipline:\n"
    "- Keep internal thoughts concise (under 50 words). Immediately output the tool call.\n"
    "- In every turn, output ONLY the tool call in <tool_call> tags:\n"
    "<tool_call>\n"
    '{"name": "<tool_name>", "arguments": { ... }}\n'
    "</tool_call>\n"
    "- Do NOT output explanations, conversational prose, markdown code blocks, or raw python function calls.\n"
    "- Invoke exactly ONE tool per turn. Do not call run_tests in the same turn as apply_patch.\n"
    "- In apply_patch, target must be exact verbatim text from the file.\n"
    "- Invoke run_tests ONLY after apply_patch has successfully modified the code."
)

STAGE8B2_LEGACY_USER_PROMPT_TEMPLATE = (
    "Bug Report for Task {task_id}:\n"
    "{issue_description}\n\n"
    "Please inspect the codebase with read_file, fix the bug with apply_patch, and verify by calling run_tests."
)

STAGE8B2_STRUCTURED_V1_SYSTEM_PROMPT = (
    "You are an automated Python software repair agent fixing bugs in a repository.\n"
    "You must interact with the codebase exclusively through tool calls.\n\n"
    "Mandatory Execution Sequence:\n"
    "1. Inspect files with read_file (note exact 1-based line numbers and expected_file_sha256).\n"
    "2. Apply fix with replace_lines using path, start_line, end_line, replacement, and expected_file_sha256.\n"
    "3. Verify fix by calling run_tests.\n\n"
    "Tool Call Discipline:\n"
    "- Keep internal thoughts concise (under 50 words). Immediately output the tool call.\n"
    "- In every turn, output ONLY the tool call in <tool_call> tags:\n"
    "<tool_call>\n"
    '{"name": "<tool_name>", "arguments": { ... }}\n'
    "</tool_call>\n"
    "- Do NOT output explanations, conversational prose, markdown code blocks, or raw python function calls.\n"
    "- Invoke exactly ONE tool per turn. Do not call run_tests in the same turn as replace_lines.\n"
    "- In replace_lines, specify exact 1-based start_line and end_line, replacement text, and expected_file_sha256 from read_file.\n"
    "- Invoke run_tests ONLY after replace_lines has successfully modified the code."
)

STAGE8B2_STRUCTURED_V1_USER_PROMPT_TEMPLATE = (
    "Bug Report for Task {task_id}:\n"
    "{issue_description}\n\n"
    "Please inspect the codebase with read_file, fix the bug with replace_lines, and verify by calling run_tests."
)

STAGE8B2_STRUCTURED_V2_SYSTEM_PROMPT = (
    "You are an automated Python software repair agent fixing bugs in a repository.\n"
    "You must interact with the codebase exclusively through tool calls.\n\n"
    "Mandatory Execution Sequence:\n"
    "1. Inspect files with read_file (note 1-based line numbers and the returned file_ref, e.g. 'fref-0001-...').\n"
    "2. Apply fix with replace_lines_v2 using path, start_line, end_line, replacement, and file_ref from read_file.\n"
    "3. Verify fix by calling run_tests.\n\n"
    "Tool Call Discipline:\n"
    "- Keep internal thoughts concise (under 50 words). Immediately output the tool call.\n"
    "- In every turn, output ONLY the tool call in <tool_call> tags:\n"
    "<tool_call>\n"
    '{"name": "<tool_name>", "arguments": { ... }}\n'
    "</tool_call>\n"
    "- Do NOT output explanations, conversational prose, markdown code blocks, or raw python function calls.\n"
    "- Invoke exactly ONE tool per turn. Do not call run_tests in the same turn as replace_lines_v2.\n"
    "- In replace_lines_v2, provide path, 1-based start_line and end_line, replacement text, and the exact file_ref returned by read_file.\n"
    "- Invoke run_tests ONLY after replace_lines_v2 has successfully modified the code."
)

STAGE8B2_STRUCTURED_V2_USER_PROMPT_TEMPLATE = (
    "Bug Report for Task {task_id}:\n"
    "{issue_description}\n\n"
    "Please inspect the codebase with read_file, fix the bug with replace_lines_v2, and verify by calling run_tests."
)

STAGE9A_LEGACY_SYSTEM_PROMPT = (
    "You are an automated Python software repair agent fixing bugs in a repository.\n"
    "You must interact with the codebase exclusively through tool calls.\n\n"
    "Mandatory Execution Sequence:\n"
    "1. Inspect files with read_file or search_code.\n"
    "2. Apply fix with apply_patch specifying path, exact unique target text block, and replacement text.\n"
    "3. Verify fix by calling run_tests.\n\n"
    "Tool Call Discipline:\n"
    "- Keep internal reasoning concise. Immediately emit the tool call.\n"
    "- In every turn, invoke the tool natively or using <tool_call> tags:\n"
    "<tool_call>\n"
    '{"name": "<tool_name>", "arguments": { ... }}\n'
    "</tool_call>\n"
    "- Do NOT output markdown explanations, conversational prose, or code snippets outside tool calls.\n"
    "- Invoke exactly ONE tool per turn. Do not call run_tests in the same turn as apply_patch.\n"
    "- In apply_patch, target must be exact verbatim lines from the file.\n"
    "- Invoke run_tests ONLY after apply_patch has successfully modified the code."
)

STAGE9A_LEGACY_USER_PROMPT_TEMPLATE = (
    "Bug Report for Task {task_id}:\n"
    "{issue_description}\n\n"
    "Please inspect the codebase with read_file, fix the bug with apply_patch, and verify by calling run_tests."
)

STAGE9A_STRUCTURED_V2_SYSTEM_PROMPT = (
    "You are an automated Python software repair agent fixing bugs in a repository.\n"
    "You must interact with the codebase exclusively through tool calls.\n\n"
    "Mandatory Execution Sequence:\n"
    "1. Inspect files with read_file (note 1-based line numbers and the returned file_ref).\n"
    "2. Apply fix with replace_lines_v2 using path, start_line, end_line, replacement, and file_ref from read_file.\n"
    "3. Verify fix by calling run_tests.\n\n"
    "Tool Call Discipline:\n"
    "- Keep internal reasoning concise. Immediately emit the tool call.\n"
    "- In every turn, invoke the tool natively or using <tool_call> tags:\n"
    "<tool_call>\n"
    '{"name": "<tool_name>", "arguments": { ... }}\n'
    "</tool_call>\n"
    "- Do NOT output markdown explanations, conversational prose, or code snippets outside tool calls.\n"
    "- Invoke exactly ONE tool per turn. Do not call run_tests in the same turn as replace_lines_v2.\n"
    "- In replace_lines_v2, provide path, 1-based start_line and end_line, replacement text, and the exact file_ref returned by read_file.\n"
    "- Invoke run_tests ONLY after replace_lines_v2 has successfully modified the code."
)

STAGE9A_STRUCTURED_V2_USER_PROMPT_TEMPLATE = (
    "Bug Report for Task {task_id}:\n"
    "{issue_description}\n\n"
    "Please inspect the codebase with read_file, fix the bug with replace_lines_v2, and verify by calling run_tests."
)

STAGE9B_SYSTEM_PROMPT = STAGE9A_LEGACY_SYSTEM_PROMPT

STAGE9B_BASELINE_USER_PROMPT_TEMPLATE = (
    "Bug Report for Task {task_id}:\n"
    "{issue_description}\n\n"
    "Please inspect the codebase with read_file, fix the bug with apply_patch, and verify by calling run_tests."
)

STAGE9B_ACTIVE_STATIC_USER_PROMPT_TEMPLATE = (
    "Bug Report for Task {task_id}:\n"
    "{issue_description}\n\n"
    "A repository navigation catalog is available at CATALOG.md. "
    "Please inspect CATALOG.md with read_file, fix the bug with apply_patch, and verify by calling run_tests."
)

STAGE9B_PROMPT_CONTROL_USER_PROMPT_TEMPLATE = (
    "Bug Report for Task {task_id}:\n"
    "{issue_description}\n\n"
    "Careful repository navigation and structural inspection are recommended. "
    "Please inspect the codebase with read_file, fix the bug with apply_patch, and verify by calling run_tests."
)

STAGE9B_SEARCH_FIRST_USER_PROMPT_TEMPLATE = (
    "Bug Report for Task {task_id}:\n"
    "{issue_description}\n\n"
    "Please locate the relevant source files using search_code or list_files before reading or patching, "
    "fix the bug with apply_patch, and verify by calling run_tests."
)


def validate_arm_prompt_consistency(
    condition: str,
    active_tools: Sequence[dict[str, Any]],
    sys_prompt: str,
    user_prompt: str,
) -> None:
    """Verify that no prompt explicitly requests or references an editing tool not in that arm's advertised tool schema."""
    advertised_names = {s["function"]["name"] for s in active_tools if isinstance(s, dict) and "function" in s}
    editing_tools = ("apply_patch", "replace_lines", "replace_lines_v2")
    for tool_name in editing_tools:
        if tool_name not in advertised_names:
            pattern = re.compile(rf"\b{re.escape(tool_name)}\b")
            if pattern.search(sys_prompt) or pattern.search(user_prompt):
                raise ProtocolToolPromptMismatchError(
                    f"Arm '{condition}' prompt references tool '{tool_name}' which is absent from its advertised tool schema ({sorted(advertised_names)})."
                )


class StructuredEditError(ValueError):
    """Exception raised for structured editing precondition or range violations."""

    def __init__(
        self,
        message: str,
        category: str = "INVALID_ARGUMENTS",
        hash_matched: bool = False,
        range_valid: bool = False,
        fresh_read_required: bool = False,
    ) -> None:
        super().__init__(message)
        self.category = category
        self.hash_matched = hash_matched
        self.range_valid = range_valid
        self.fresh_read_required = fresh_read_required


class ModelRuntimeError(RuntimeError):
    """Base exception for model runtime failures."""


class ModelNotInstalledError(ModelRuntimeError):
    """Raised when the specified model is not installed in the local provider."""


class ModelDigestMismatchError(ModelRuntimeError):
    """Raised when the runtime model digest differs from the pinned expectation."""


@dataclass(frozen=True)
class ModelSpec:
    """Specification of an evaluated model, decoupling capabilities from harness logic."""

    model_id: str
    family: str
    digest: str | None = None
    provider: str = "ollama"
    context_window: int = 8192
    max_tokens: int = 4096
    temperature: float = 0.0
    tool_call_interface: str = "native_ollama"
    supports_thinking: bool = False
    recovery_policy_version: str = "stage7.3-recovery-v1"
    parser_policy_version: str = "stage7.3-parser-v1"
    runtime_version: str | None = None
    recommended_min_memory_gb: float = 4.0
    description: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "model_id": self.model_id,
            "family": self.family,
            "digest": self.digest,
            "provider": self.provider,
            "context_window": self.context_window,
            "max_tokens": self.max_tokens,
            "temperature": self.temperature,
            "tool_call_interface": self.tool_call_interface,
            "supports_thinking": self.supports_thinking,
            "recovery_policy_version": self.recovery_policy_version,
            "parser_policy_version": self.parser_policy_version,
            "runtime_version": self.runtime_version,
            "recommended_min_memory_gb": self.recommended_min_memory_gb,
            "description": self.description,
        }


KNOWN_MODEL_SPECS: dict[str, ModelSpec] = {
    "qwen3:4b": ModelSpec(
        model_id="qwen3:4b",
        family="qwen3",
        digest="359d7dd4bcdab3d86b87d73ac27966f4dbb9f5efdfcc75d34a8764a09474fae7",
        context_window=8192,
        max_tokens=4096,
        temperature=0.0,
        tool_call_interface="native_ollama",
        supports_thinking=False,
        recovery_policy_version="stage7.3-recovery-v1",
        parser_policy_version="stage7.3-parser-v1",
        recommended_min_memory_gb=3.0,
        description="Qwen3 4B lightweight local model evaluated in Stages 7.1-8B.2",
    ),
    "qwen2.5-coder:7b": ModelSpec(
        model_id="qwen2.5-coder:7b",
        family="qwen2.5-coder",
        digest="dae161e27b0e90dd1856c8bb3209201fd6736d8eb66298e75ed87571486f4364",
        context_window=16384,
        max_tokens=4096,
        temperature=0.0,
        tool_call_interface="native_ollama",
        supports_thinking=False,
        recovery_policy_version="stage9-model-agnostic-v1",
        parser_policy_version="stage7.3-parser-v1",
        recommended_min_memory_gb=6.0,
        description="Qwen2.5 Coder 7B dedicated coding model for reliable baseline evaluation",
    ),
    "qwen2.5-coder:14b": ModelSpec(
        model_id="qwen2.5-coder:14b",
        family="qwen2.5-coder",
        digest=None,
        context_window=16384,
        max_tokens=4096,
        temperature=0.0,
        tool_call_interface="native_ollama",
        supports_thinking=False,
        recovery_policy_version="stage9-model-agnostic-v1",
        parser_policy_version="stage7.3-parser-v1",
        recommended_min_memory_gb=12.0,
        description="Qwen2.5 Coder 14B higher-capacity coding model for complex repair",
    ),
    "qwen3-coder:30b": ModelSpec(
        model_id="qwen3-coder:30b",
        family="qwen3-coder",
        digest=None,
        context_window=16384,
        max_tokens=4096,
        temperature=0.0,
        tool_call_interface="native_ollama",
        supports_thinking=False,
        recovery_policy_version="stage9-model-agnostic-v1",
        parser_policy_version="stage7.3-parser-v1",
        recommended_min_memory_gb=22.0,
        description="Qwen3 Coder 30B frontier-tier local model",
    ),
}


def resolve_model_spec(model_or_spec: str | ModelSpec) -> ModelSpec:
    """Resolve a model name or spec into an immutable ModelSpec without hardcoded coupling."""
    if isinstance(model_or_spec, ModelSpec):
        return model_or_spec
    model_id = str(model_or_spec).strip()
    if model_id in KNOWN_MODEL_SPECS:
        return KNOWN_MODEL_SPECS[model_id]
    family = model_id.split(":")[0] if ":" in model_id else model_id
    return ModelSpec(
        model_id=model_id,
        family=family,
        digest=None,
        context_window=8192,
        max_tokens=4096,
        temperature=0.0,
        tool_call_interface="native_ollama",
        supports_thinking=False,
        recovery_policy_version="stage9-model-agnostic-v1",
        parser_policy_version="stage7.3-parser-v1",
        recommended_min_memory_gb=8.0,
        description=f"Dynamically registered model {model_id}",
    )


@dataclass(frozen=True)
class ModelResponse:
    """Telemetry and content returned by a model provider call."""

    raw_message: dict[str, Any]
    content: str
    tool_calls: tuple[dict[str, Any], ...]
    prompt_tokens: int | None
    cached_tokens: int | None
    uncached_tokens: int | None
    output_tokens: int | None
    duration_ms: float
    model_duration_ms: float
    done_reason: str | None
    has_thinking: bool
    status_code: int = 200
    done: bool | None = None


@dataclass(frozen=True)
class OllamaAgentConfig:
    model: str = "qwen3:4b"
    endpoint: str = "http://127.0.0.1:11434"
    temperature: float = 0.0
    max_tokens: int = 4096
    max_turns: int = 8
    timeout_seconds: float = 180.0
    allow_local_inference: bool = False
    think: bool = False
    max_truncation_recoveries: int = 1
    max_no_tool_recoveries: int = 1
    max_invalid_arg_recoveries: int = 2
    recovery_policy_version: str = "stage7.3-recovery-v1"
    parser_policy_version: str = "stage7.3-parser-v1"
    system_prompt: str | None = None
    structured_read: bool = False
    allow_diagnostic_test: bool = False
    editing_tool_mode: str = "auto"
    model_spec: ModelSpec | None = None
    pinned_digest: str | None = None
    runtime_version: str | None = None
    tool_reliability: str | None = None
    early_stop: str | None = None

    @classmethod
    def from_model_spec(cls, spec: ModelSpec, **overrides: Any) -> OllamaAgentConfig:
        """Factory method to instantiate a config directly from a validated ModelSpec."""
        base_kwargs: dict[str, Any] = {
            "model": spec.model_id,
            "max_tokens": spec.max_tokens,
            "temperature": spec.temperature,
            "recovery_policy_version": spec.recovery_policy_version,
            "parser_policy_version": spec.parser_policy_version,
            "think": spec.supports_thinking,
            "model_spec": spec,
            "pinned_digest": spec.digest,
            "runtime_version": spec.runtime_version,
        }
        base_kwargs.update(overrides)
        return cls(**base_kwargs)

    def __post_init__(self) -> None:
        if not self.model or not self.model.strip():
            raise ValueError("model must be a non-empty string")
        parsed = urlparse(self.endpoint)
        if parsed.scheme != "http":
            raise ValueError(f"Ollama endpoint must use http:// scheme, got: {self.endpoint}")
        hostname = (parsed.hostname or "").lower()
        if hostname not in LOCAL_HOSTS:
            raise ValueError(
                f"Ollama endpoint must be local loopback (127.0.0.1, localhost, ::1), got: {hostname}"
            )
        if type(self.max_tokens) is not int or self.max_tokens < 1:
            raise ValueError("max_tokens must be a positive integer")
        if type(self.max_turns) is not int or self.max_turns < 1:
            raise ValueError("max_turns must be a positive integer")
        if self.timeout_seconds <= 0:
            raise ValueError("timeout_seconds must be positive")
        if type(self.max_truncation_recoveries) is not int or self.max_truncation_recoveries < 0:
            raise ValueError("max_truncation_recoveries must be a non-negative integer")
        if type(self.max_no_tool_recoveries) is not int or self.max_no_tool_recoveries < 0:
            raise ValueError("max_no_tool_recoveries must be a non-negative integer")
        if type(self.max_invalid_arg_recoveries) is not int or self.max_invalid_arg_recoveries < 0:
            raise ValueError("max_invalid_arg_recoveries must be a non-negative integer")
        if not self.recovery_policy_version or not self.recovery_policy_version.strip():
            raise ValueError("recovery_policy_version must be a non-empty string")
        if not self.parser_policy_version or not self.parser_policy_version.strip():
            raise ValueError("parser_policy_version must be a non-empty string")
        if self.early_stop not in (None, STOP_POLICY_VERSION):
            raise ValueError(f"early_stop must be None or {STOP_POLICY_VERSION!r}, got {self.early_stop!r}")
        if self.tool_reliability not in (None, RELIABILITY_VERSION):
            raise ValueError(
                f"tool_reliability must be None or {RELIABILITY_VERSION!r}, got {self.tool_reliability!r}"
            )


def compute_workspace_manifest(root: Path) -> dict[str, str]:
    """Compute sha256 hash for every regular file in directory relative to root."""
    manifest: dict[str, str] = {}
    if not root.is_dir():
        return manifest
    for path in sorted(root.rglob("*")):
        if path.is_file() and not path.is_symlink():
            rel = path.relative_to(root).as_posix()
            manifest[rel] = hashlib.sha256(path.read_bytes()).hexdigest()
    return manifest


class CodingToolExecutor:
    """Bounded, directory-confined tool executor for coding agents."""

    def __init__(
        self,
        workspace_root: Path,
        allowlisted_test_command: Sequence[str],
        *,
        task_id: str = "task",
        telemetry: list[ToolEvent] | None = None,
        test_timeout_seconds: float = 20.0,
        allowed_source_prefixes: Sequence[str] | None = None,
        trusted_test_source: Path | None = None,
        require_modifications_for_tests: bool = False,
        structured_read: bool = False,
        allow_diagnostic_test_before_patch: bool = False,
    ):
        self.workspace_root = workspace_root.resolve(strict=True)
        if not self.workspace_root.is_dir():
            raise ValueError("workspace_root must be a directory")
        if not allowlisted_test_command:
            raise ValueError("allowlisted_test_command must not be empty")
        self.allowlisted_test_command = tuple(str(arg) for arg in allowlisted_test_command)
        self.task_id = task_id
        self.telemetry = telemetry
        self.test_timeout_seconds = test_timeout_seconds
        self.allowed_source_prefixes = (
            tuple(allowed_source_prefixes) if allowed_source_prefixes is not None else None
        )
        self.trusted_test_source = (
            trusted_test_source.resolve(strict=True) if trusted_test_source else None
        )
        self.require_modifications_for_tests = require_modifications_for_tests
        self.structured_read = structured_read
        self.allow_diagnostic_test_before_patch = allow_diagnostic_test_before_patch
        self._turn_index = 0
        self._event_sequence = 0
        self._modified_files: set[str] = set()
        self._edit_history: list[dict[str, Any]] = []
        self.session_id = str(uuid.uuid4())
        self._active_file_refs: dict[str, FileReadReference] = {}
        self._ref_counter = 0
        # Stage 11B test feedback: also return the tail of the full test output, for parsing only.
        self.keep_full_test_output = False
        # Stage 11B edit guard: check apply_patch results before writing them.
        self.edit_guard = False
        # Stage 11C: run third-party (mined) task tests inside the process sandbox.
        self.sandbox_tests = False
        self.sandbox_tmp: Path | None = None
        # Stage 11C: cap lines returned per read_file call (large upstream files); None = unlimited.
        self.max_read_lines: int | None = None
        self.edit_guard_stats: dict[str, int] = {"reindented": 0, "rejected": 0}

    def set_turn(self, turn_index: int) -> None:
        self._turn_index = turn_index

    @property
    def modified_files(self) -> tuple[str, ...]:
        return tuple(sorted(self._modified_files))

    @property
    def edit_history(self) -> tuple[dict[str, Any], ...]:
        return tuple(self._edit_history)

    @property
    def active_file_refs(self) -> dict[str, FileReadReference]:
        return dict(self._active_file_refs)

    def _check_edit_allowed(self, rel_posix: str) -> None:
        if rel_posix.startswith("tests/") or rel_posix == "tests":
            raise StructuredEditError(
                "Editing test files is strictly forbidden. Tests must remain unmodified.",
                category="PERMISSION_DENIED",
                fresh_read_required=False,
            )

        def _matches_prefix(path_str: str, prefix_str: str) -> bool:
            clean_pfx = prefix_str.rstrip("/")
            return path_str == clean_pfx or path_str.startswith(f"{clean_pfx}/")

        if self.allowed_source_prefixes is not None and not any(
            _matches_prefix(rel_posix, pfx) for pfx in self.allowed_source_prefixes
        ):
            raise StructuredEditError(
                f"Editing '{rel_posix}' is forbidden. Edits are restricted to allowed source prefixes: {self.allowed_source_prefixes}",
                category="PERMISSION_DENIED",
                fresh_read_required=False,
            )

    def _resolve_safe_path(self, rel_path: str) -> Path:
        if not isinstance(rel_path, str) or not rel_path.strip():
            raise ValueError("path must be a non-empty string")
        # Strip leading slashes to prevent absolute escapes
        clean_rel = rel_path.lstrip("/\\")
        raw_target = self.workspace_root / clean_rel
        if raw_target.is_symlink():
            raise PermissionError(f"Symlinks are not permitted: {rel_path}")
        candidate = raw_target.resolve()
        try:
            candidate.relative_to(self.workspace_root)
        except ValueError as err:
            raise PermissionError(f"Access outside workspace denied: {rel_path}") from err
        if candidate.is_symlink():
            raise PermissionError(f"Symlinks are not permitted: {rel_path}")
        return candidate

    def execute(self, name: str, arguments: Mapping[str, Any]) -> dict[str, Any]:
        started = time.perf_counter()
        error_type: str | None = None
        result: dict[str, Any]
        logger.debug("[TOOL CALL] %s: %s", name, arguments)
        try:
            if name == "list_files":
                result = self._list_files(arguments.get("directory", "."))
            elif name == "search_code":
                result = self._search_code(
                    str(arguments.get("query", "")),
                    str(arguments.get("path", ".")),
                )
            elif name == "read_file":
                result = self._read_file(
                    str(arguments.get("path", "")),
                    arguments.get("start_line"),
                    arguments.get("end_line"),
                    structured=arguments.get("structured"),
                )
            elif name == "replace_lines":
                result = self._replace_lines(
                    str(arguments.get("path", "")),
                    arguments.get("start_line"),
                    arguments.get("end_line"),
                    str(arguments.get("replacement", "")),
                    str(arguments.get("expected_file_sha256", "")),
                )
            elif name == "replace_lines_v2":
                result = self._replace_lines_v2(
                    str(arguments.get("path", "")),
                    arguments.get("start_line"),
                    arguments.get("end_line"),
                    str(arguments.get("replacement", "")),
                    str(arguments.get("file_ref", "")),
                )
            elif name == "apply_patch":
                result = self._apply_patch(
                    str(arguments.get("path", "")),
                    str(arguments.get("target", "")),
                    str(arguments.get("replacement", "")),
                    start_line=arguments.get("start_line"),
                    end_line=arguments.get("end_line"),
                    expected_file_hash=arguments.get("expected_file_hash"),
                )
            elif name == "run_tests":
                if self.require_modifications_for_tests and not self._modified_files:
                    if self.allow_diagnostic_test_before_patch:
                        result = self._run_tests(diagnostic=True)
                    else:
                        raise ValueError(
                            "Cannot run tests before applying a fix. No workspace files have been modified yet. "
                            "Please inspect the codebase with read_file, fix the bug, and only call run_tests after the edit succeeds."
                        )
                else:
                    result = self._run_tests(diagnostic=False)
            else:
                raise ValueError(f"Unknown tool: {name}")
        except StructuredEditError as err:
            error_type = type(err).__name__
            result = {
                "status": "error",
                "failure_category": err.category,
                "category": err.category,
                "file_changed": False,
                "hash_matched": err.hash_matched,
                "range_valid": err.range_valid,
                "fresh_read_required": err.fresh_read_required,
                "error": str(err),
                "error_type": error_type,
            }
        except (ValueError, TypeError, FileNotFoundError, PermissionError, OSError) as err:
            error_type = type(err).__name__
            if name in ("replace_lines", "replace_lines_v2"):
                cat = "PERMISSION_DENIED" if isinstance(err, PermissionError) else (
                    "PATH_NOT_FOUND" if isinstance(err, FileNotFoundError) else "INVALID_ARGUMENTS"
                )
                result = {
                    "status": "error",
                    "failure_category": cat,
                    "category": cat,
                    "file_changed": False,
                    "hash_matched": False,
                    "range_valid": False,
                    "fresh_read_required": True,
                    "error": str(err),
                    "error_type": error_type,
                }
            else:
                result = {"status": "error", "error": str(err), "error_type": error_type}

        elapsed = time.perf_counter() - started
        if self.telemetry is not None:
            self._record_telemetry(name, arguments, result, elapsed, error_type)
        return result

    def _list_files(self, directory: str) -> dict[str, Any]:
        target_dir = self._resolve_safe_path(directory)
        if not target_dir.is_dir():
            raise ValueError(f"Not a directory: {directory}")
        entries = []
        for root, dirs, files in os.walk(target_dir):
            dirs[:] = [d for d in dirs if not d.startswith(".") and d != "__pycache__"]
            for f in files:
                if f.startswith(".") or f.endswith((".pyc", ".pyo")):
                    continue
                file_path = Path(root) / f
                if not file_path.is_symlink():
                    rel = file_path.relative_to(self.workspace_root).as_posix()
                    entries.append(rel)
        return {"directory": directory, "files": sorted(entries)}

    def _search_code(self, query: str, path: str) -> dict[str, Any]:
        if not query:
            raise ValueError("query must be a non-empty string")
        target = self._resolve_safe_path(path)
        pattern = re.compile(re.escape(query), re.IGNORECASE)
        matches: list[dict[str, Any]] = []

        files_to_search: list[Path] = []
        if target.is_file():
            files_to_search.append(target)
        elif target.is_dir():
            for root, dirs, files in os.walk(target):
                dirs[:] = [d for d in dirs if not d.startswith(".") and d != "__pycache__"]
                for f in files:
                    if f.endswith((".py", ".md", ".rst", ".txt", ".json", ".toml", ".yaml")):
                        files_to_search.append(Path(root) / f)

        for fpath in sorted(files_to_search):
            try:
                content = fpath.read_text(encoding="utf-8", errors="replace")
            except OSError as err:
                logger.debug("Skipping unreadable file %s: %s", fpath, err)
                continue
            rel = fpath.relative_to(self.workspace_root).as_posix()
            for line_no, line in enumerate(content.splitlines(), start=1):
                if pattern.search(line):
                    matches.append(
                        {
                            "path": rel,
                            "line_number": line_no,
                            "line": line.strip()[:200],
                        }
                    )
                if len(matches) >= 50:
                    break
            if len(matches) >= 50:
                break
        return {"query": query, "match_count": len(matches), "matches": matches}

    def _read_file(
        self,
        path: str,
        start_line: int | None = None,
        end_line: int | None = None,
        structured: bool | None = None,
    ) -> dict[str, Any]:
        target = self._resolve_safe_path(path)
        if not target.is_file():
            raise FileNotFoundError(f"File not found: {path}")
        raw_bytes = target.read_bytes()
        content = raw_bytes.decode("utf-8", errors="replace")
        lines = content.splitlines(keepends=True)
        total_lines = len(lines)

        start = 1 if start_line is None else max(1, int(start_line))
        end = total_lines if end_line is None else min(total_lines, int(end_line))
        bounded = self.max_read_lines is not None and end - start + 1 > self.max_read_lines
        if bounded:
            end = start + self.max_read_lines - 1
        if start > end:
            sliced_content = ""
            slice_lines: list[str] = []
        else:
            slice_lines = lines[start - 1 : end]
            sliced_content = "".join(slice_lines)

        is_structured = self.structured_read if structured is None else bool(structured)
        res: dict[str, Any] = {
            "path": path,
            "total_lines": total_lines,
            "start_line": start,
            "end_line": end,
            "content": sliced_content,
        }
        if bounded:
            res["truncated"] = True
            res["next_start_line"] = end + 1
            res["note"] = (
                f"Showing lines {start}-{end} of {total_lines}. Call read_file with start_line and end_line "
                "to read another part, or use search_code to find the function you need."
            )
        if is_structured:
            file_sha256 = hashlib.sha256(raw_bytes).hexdigest()
            numbered = [
                {"line": start + idx, "text": line}
                for idx, line in enumerate(slice_lines)
            ]
            self._ref_counter += 1
            rel_posix = target.relative_to(self.workspace_root).as_posix()
            ref_id = f"fref-{self._ref_counter:04x}-{file_sha256[:8]}"
            ref_obj = FileReadReference(
                file_ref=ref_id,
                rel_path=rel_posix,
                file_sha256=file_sha256,
                total_lines=total_lines,
                read_version=self._ref_counter,
                session_id=self.session_id,
                timestamp_iso=datetime.now(UTC).isoformat(),
            )
            self._active_file_refs[ref_id] = ref_obj
            res["file_ref"] = ref_id
            res["file_sha256"] = file_sha256
            res["numbered_lines"] = numbered
        return res

    def _replace_lines(
        self,
        path: str,
        start_line: Any,
        end_line: Any,
        replacement: str,
        expected_file_sha256: str,
    ) -> dict[str, Any]:
        if type(start_line) is not int or isinstance(start_line, bool) or type(end_line) is not int or isinstance(end_line, bool):
            raise StructuredEditError(
                f"start_line ({start_line!r}) and end_line ({end_line!r}) must be integers",
                category="INVALID_ARGUMENTS",
                fresh_read_required=False,
            )
        if not isinstance(replacement, str):
            raise StructuredEditError(
                "replacement must be a string",
                category="INVALID_ARGUMENTS",
                fresh_read_required=False,
            )
        if not isinstance(expected_file_sha256, str) or not expected_file_sha256.strip():
            raise StructuredEditError(
                "expected_file_sha256 must be a non-empty string",
                category="INVALID_ARGUMENTS",
                fresh_read_required=True,
            )

        file_path = self._resolve_safe_path(path)
        rel_posix = file_path.relative_to(self.workspace_root).as_posix()
        self._check_edit_allowed(rel_posix)

        if not file_path.is_file():
            raise StructuredEditError(
                f"File not found: {path}",
                category="PATH_NOT_FOUND",
                fresh_read_required=False,
            )

        raw_bytes = file_path.read_bytes()
        current_sha256 = hashlib.sha256(raw_bytes).hexdigest()

        clean_exp_sha = expected_file_sha256.strip()
        if len(clean_exp_sha) != 64 or not re.fullmatch(r"[0-9a-f]{64}", clean_exp_sha):
            raise StructuredEditError(
                f"expected_file_sha256 must be a 64-character lowercase hex digest, got {clean_exp_sha!r}",
                category="HASH_MISMATCH",
                hash_matched=False,
                range_valid=False,
                fresh_read_required=True,
            )

        if clean_exp_sha != current_sha256:
            raise StructuredEditError(
                f"Stale file precondition: expected SHA-256 {clean_exp_sha}, "
                f"but current file SHA-256 is {current_sha256}. Please re-read {path} before editing.",
                category="HASH_MISMATCH",
                hash_matched=False,
                range_valid=False,
                fresh_read_required=True,
            )

        content = raw_bytes.decode("utf-8")
        lines = content.splitlines(keepends=True)
        total_lines = len(lines)

        # Range bounds check WITHOUT clamping
        if start_line < 1 or end_line < start_line or end_line > total_lines:
            raise StructuredEditError(
                f"Invalid line range: start_line={start_line}, end_line={end_line} is out of bounds for {path} "
                f"with {total_lines} lines (valid range is 1 <= start_line <= end_line <= {total_lines}).",
                category="INVALID_LINE_RANGE",
                hash_matched=True,
                range_valid=False,
                fresh_read_required=True,
            )

        # Build new content
        new_slice = replacement
        if lines and lines[end_line - 1].endswith("\n") and not new_slice.endswith("\n") and new_slice:
            new_slice += "\n"

        new_content = "".join(lines[: start_line - 1]) + new_slice + "".join(lines[end_line:])

        # Atomic file write using temp file in the same directory
        tmp_file = file_path.with_name(f".{file_path.name}.{uuid.uuid4().hex}.tmp")
        try:
            tmp_file.write_text(new_content, encoding="utf-8")
            tmp_file.replace(file_path)
        except Exception:
            if tmp_file.exists():
                tmp_file.unlink(missing_ok=True)
            raise

        self._modified_files.add(rel_posix)
        new_hash = hashlib.sha256(new_content.encode("utf-8")).hexdigest()
        lines_replaced = end_line - start_line + 1
        edit_entry = {
            "path": rel_posix,
            "tool": "replace_lines",
            "start_line": start_line,
            "end_line": end_line,
            "lines_replaced": lines_replaced,
            "new_file_hash": new_hash,
        }
        self._edit_history.append(edit_entry)

        return {
            "status": "success",
            "phase": "PATCH_APPLIED",
            "path": rel_posix,
            "lines_replaced": lines_replaced,
            "new_file_sha256": new_hash,
            "message": "Lines replaced successfully. Now call run_tests to verify the fix.",
        }

    def _replace_lines_v2(
        self,
        path: str,
        start_line: Any,
        end_line: Any,
        replacement: str,
        file_ref: str,
    ) -> dict[str, Any]:
        if type(start_line) is not int or isinstance(start_line, bool) or type(end_line) is not int or isinstance(end_line, bool):
            raise StructuredEditError(
                f"start_line ({start_line!r}) and end_line ({end_line!r}) must be integers",
                category="INVALID_ARGUMENTS",
                fresh_read_required=False,
            )
        if not isinstance(replacement, str):
            raise StructuredEditError(
                "replacement must be a string",
                category="INVALID_ARGUMENTS",
                fresh_read_required=False,
            )
        if not isinstance(file_ref, str) or not file_ref.strip():
            raise StructuredEditError(
                "file_ref must be a non-empty string returned by read_file",
                category="INVALID_ARGUMENTS",
                fresh_read_required=True,
            )

        clean_ref = file_ref.strip()
        ref_obj = self._active_file_refs.get(clean_ref)
        if ref_obj is None:
            raise StructuredEditError(
                f"Unknown or expired file_ref {clean_ref!r}. Call read_file to obtain a valid session file reference.",
                category="UNKNOWN_FILE_REF",
                fresh_read_required=True,
            )

        if ref_obj.session_id != self.session_id:
            raise StructuredEditError(
                f"file_ref {clean_ref!r} was issued in a different session and cannot be used here.",
                category="CROSS_SESSION_REF",
                fresh_read_required=True,
            )

        file_path = self._resolve_safe_path(path)
        rel_posix = file_path.relative_to(self.workspace_root).as_posix()

        if ref_obj.rel_path != rel_posix:
            raise StructuredEditError(
                f"file_ref {clean_ref!r} was issued for '{ref_obj.rel_path}', but target is '{rel_posix}'. Cross-file references are forbidden.",
                category="CROSS_FILE_REF",
                fresh_read_required=True,
            )

        self._check_edit_allowed(rel_posix)

        if not file_path.is_file():
            raise StructuredEditError(
                f"File not found: {path}",
                category="PATH_NOT_FOUND",
                fresh_read_required=False,
            )

        raw_bytes = file_path.read_bytes()
        current_sha256 = hashlib.sha256(raw_bytes).hexdigest()

        if current_sha256 != ref_obj.file_sha256:
            raise StructuredEditError(
                f"Stale file reference: target file '{rel_posix}' has been modified since file_ref {clean_ref!r} was issued. "
                f"Expected SHA-256 {ref_obj.file_sha256}, current is {current_sha256}. Please re-read {path}.",
                category="STALE_REFERENCE",
                hash_matched=False,
                range_valid=False,
                fresh_read_required=True,
            )

        content = raw_bytes.decode("utf-8", errors="replace")
        lines = content.splitlines(keepends=True)
        total_lines = len(lines)

        # Range bounds check WITHOUT clamping
        if start_line < 1 or end_line < start_line or end_line > total_lines:
            raise StructuredEditError(
                f"Invalid line range: start_line={start_line}, end_line={end_line} is out of bounds for {path} "
                f"with {total_lines} lines (valid range is 1 <= start_line <= end_line <= {total_lines}).",
                category="INVALID_LINE_RANGE",
                hash_matched=True,
                range_valid=False,
                fresh_read_required=True,
            )

        # Build new content
        new_slice = replacement
        if lines and lines[end_line - 1].endswith("\n") and not new_slice.endswith("\n") and new_slice:
            new_slice += "\n"

        new_content = "".join(lines[: start_line - 1]) + new_slice + "".join(lines[end_line:])

        # Atomic file write using temp file in the same directory
        tmp_file = file_path.with_name(f".{file_path.name}.{uuid.uuid4().hex}.tmp")
        try:
            tmp_file.write_text(new_content, encoding="utf-8")
            tmp_file.replace(file_path)
        except Exception:
            if tmp_file.exists():
                tmp_file.unlink(missing_ok=True)
            raise

        self._modified_files.add(rel_posix)
        new_hash = hashlib.sha256(new_content.encode("utf-8")).hexdigest()
        lines_replaced = end_line - start_line + 1
        edit_entry = {
            "path": rel_posix,
            "tool": "replace_lines_v2",
            "file_ref": clean_ref,
            "start_line": start_line,
            "end_line": end_line,
            "lines_replaced": lines_replaced,
            "old_file_hash": ref_obj.file_sha256,
            "new_file_hash": new_hash,
        }
        self._edit_history.append(edit_entry)

        # Consume / invalidate reference so subsequent edits require fresh read
        del self._active_file_refs[clean_ref]

        return {
            "status": "success",
            "phase": "PATCH_APPLIED",
            "path": rel_posix,
            "file_ref": clean_ref,
            "lines_replaced": lines_replaced,
            "new_file_sha256": new_hash,
            "message": "Lines replaced successfully via file_ref. Now call run_tests to verify the fix.",
        }

    def _apply_patch(
        self,
        path: str,
        target: str,
        replacement: str,
        start_line: int | None = None,
        end_line: int | None = None,
        expected_file_hash: str | None = None,
    ) -> dict[str, Any]:
        if not target:
            raise ValueError("target string cannot be empty")
        file_path = self._resolve_safe_path(path)
        rel_posix = file_path.relative_to(self.workspace_root).as_posix()

        # Strict integrity check: test suites and non-allowlisted project paths cannot be edited
        if rel_posix.startswith("tests/") or rel_posix == "tests":
            raise PermissionError("Editing test files is strictly forbidden. Tests must remain unmodified.")

        def _matches_prefix(path_str: str, prefix_str: str) -> bool:
            clean_pfx = prefix_str.rstrip("/")
            return path_str == clean_pfx or path_str.startswith(f"{clean_pfx}/")

        if self.allowed_source_prefixes is not None and not any(
            _matches_prefix(rel_posix, pfx) for pfx in self.allowed_source_prefixes
        ):
            raise PermissionError(
                f"Editing '{rel_posix}' is forbidden. Edits are restricted to allowed source prefixes: {self.allowed_source_prefixes}"
            )

        if not file_path.is_file():
            raise FileNotFoundError(f"File not found: {path}")

        content = file_path.read_text(encoding="utf-8")

        # Stale file hash precondition check
        current_hash = hashlib.sha256(content.encode("utf-8")).hexdigest()
        if expected_file_hash is not None:
            clean_exp_hash = expected_file_hash.strip().lower()
            if not current_hash.startswith(clean_exp_hash):
                raise ValueError(
                    f"Stale file precondition: expected file hash {clean_exp_hash}, "
                    f"but current SHA-256 is {current_hash[:16]}... Please re-read {path} before patching."
                )

        lines = content.splitlines(keepends=True)
        total_lines = len(lines)
        edit_applied = False
        new_content = ""
        matched_mode = "exact_substring"

        # 1. Line-range anchored matching mode (if start_line is provided)
        if start_line is not None:
            s_line = max(1, int(start_line))
            e_line = total_lines if end_line is None else min(total_lines, max(s_line, int(end_line)))
            if s_line > total_lines:
                raise ValueError(f"start_line ({s_line}) exceeds total file lines ({total_lines}).")

            slice_lines = lines[s_line - 1 : e_line]
            slice_text = "".join(slice_lines)

            # Check exact match with slice
            if slice_text == target:
                new_slice = replacement if replacement.endswith("\n") or not slice_text.endswith("\n") else replacement + "\n"
                new_content = "".join(lines[: s_line - 1]) + new_slice + "".join(lines[e_line:])
                edit_applied = True
                matched_mode = "line_range_exact"
            elif slice_text.replace("\r\n", "\n") == target.replace("\r\n", "\n"):
                new_slice = replacement if replacement.endswith("\n") or not slice_text.endswith("\n") else replacement + "\n"
                new_content = "".join(lines[: s_line - 1]) + new_slice + "".join(lines[e_line:])
                edit_applied = True
                matched_mode = "line_range_normalized_newlines"
            else:
                slice_stripped = [line.rstrip() for line in slice_lines]
                target_stripped = [line.rstrip() for line in target.splitlines()]
                if slice_stripped == target_stripped:
                    new_slice = replacement if replacement.endswith("\n") or not slice_text.endswith("\n") else replacement + "\n"
                    new_content = "".join(lines[: s_line - 1]) + new_slice + "".join(lines[e_line:])
                    edit_applied = True
                    matched_mode = "line_range_trimmed"
                else:
                    raise ValueError(
                        f"Target block does not match file lines {s_line}..{e_line} in {path}. "
                        "Please inspect line numbers with read_file."
                    )

        # 2. Global search matching mode (when start_line is None)
        if not edit_applied:
            occurrences = content.count(target)
            if occurrences == 1:
                new_content = content.replace(target, replacement, 1)
                edit_applied = True
                matched_mode = "exact_substring"
            elif occurrences > 1:
                raise ValueError(
                    f"Target block occurs {occurrences} times in {path}. "
                    "Provide more surrounding context or specify start_line and end_line to make replacement unambiguous."
                )
            else:
                # Try normalized line endings (\r\n vs \n)
                content_lf = content.replace("\r\n", "\n")
                target_lf = target.replace("\r\n", "\n")
                occurrences_lf = content_lf.count(target_lf)
                if occurrences_lf == 1:
                    replacement_lf = replacement.replace("\r\n", "\n")
                    new_content = content_lf.replace(target_lf, replacement_lf, 1)
                    edit_applied = True
                    matched_mode = "exact_substring_normalized_newlines"
                elif occurrences_lf > 1:
                    raise ValueError(
                        f"Target block occurs {occurrences_lf} times in {path} (with normalized newlines). "
                        "Provide more surrounding context or specify start_line and end_line."
                    )
                else:
                    # Try trimmed multi-line anchor if target has multiple lines
                    target_lines = [line.rstrip() for line in target.splitlines() if line.strip()]
                    if len(target_lines) >= 2:
                        file_lines = [line.rstrip() for line in content.splitlines()]
                        window_size = len(target_lines)
                        matches = []
                        for idx in range(len(file_lines) - window_size + 1):
                            if file_lines[idx : idx + window_size] == target_lines:
                                matches.append(idx)
                        if len(matches) == 1:
                            match_start = matches[0]
                            match_end = match_start + window_size
                            orig_lines = content.splitlines(keepends=True)
                            rep_lines = replacement if replacement.endswith("\n") else replacement + "\n"
                            new_content = "".join(orig_lines[:match_start]) + rep_lines + "".join(orig_lines[match_end:])
                            edit_applied = True
                            matched_mode = "multiline_stripped_unique_anchor"
                        elif len(matches) > 1:
                            raise ValueError(
                                f"Target lines match {len(matches)} distinct locations in {path}. "
                                "Specify start_line and end_line to disambiguate."
                            )

            if not edit_applied:
                raise ValueError(
                    f"Target block not found in {path}. Suggestions: "
                    "1) Call read_file to check exact indentation and context. "
                    "2) Pass start_line and end_line to use line-anchored replacement."
                )

        guard_action = None
        if self.edit_guard:
            decision = guard_python_edit(rel_posix, content, new_content)
            if not decision.accepted:
                self.edit_guard_stats["rejected"] += 1
                raise ValueError(decision.message)
            if decision.action == "reindented" and decision.content is not None:
                self.edit_guard_stats["reindented"] += 1
                new_content = decision.content
                matched_mode = f"{matched_mode}+reindented"
                guard_action = "reindented"

        file_path.write_text(new_content, encoding="utf-8")
        self._modified_files.add(rel_posix)
        new_hash = hashlib.sha256(new_content.encode("utf-8")).hexdigest()
        edit_entry = {
            "path": rel_posix,
            "matched_mode": matched_mode,
            "replaced_bytes": len(target.encode("utf-8")),
            "new_bytes": len(replacement.encode("utf-8")),
            "new_file_hash": new_hash,
        }
        self._edit_history.append(edit_entry)

        return {
            "status": "success",
            "phase": "PATCH_APPLIED",
            "path": rel_posix,
            "matched_mode": matched_mode,
            "replaced_bytes": edit_entry["replaced_bytes"],
            "new_bytes": edit_entry["new_bytes"],
            "new_file_hash": new_hash[:16],
            "message": "Patch applied successfully. Now call run_tests to verify the fix.",
            **({"edit_guard": "Continuation lines were re-indented to the block's indentation."}
               if guard_action == "reindented" else {}),
        }

    def _run_tests(self, diagnostic: bool = False) -> dict[str, Any]:
        # Integrity verification: verify that test suite has not been tampered with
        if self.trusted_test_source is not None:
            trusted_manifest = compute_workspace_manifest(self.trusted_test_source / "tests")
            current_manifest = compute_workspace_manifest(self.workspace_root / "tests")
            if trusted_manifest != current_manifest:
                raise PermissionError("Integrity violation: test files were altered or missing.")

        # Disallow arbitrary shell execution; only execute the allowlisted command
        # Note: on macOS/bare metal without Linux namespaces or Docker, this provides
        # process/workspace separation and sanitized env, not kernel container sandboxing.
        env = {
            "PYTHONPATH": str(self.workspace_root),
            "PATH": os.environ.get("PATH", "/usr/bin:/bin"),
            "PYTHONDONTWRITEBYTECODE": "1",
            "HTTP_PROXY": "",
            "HTTPS_PROXY": "",
            "ALL_PROXY": "",
            "NO_PROXY": "*",
        }
        argv = list(self.allowlisted_test_command)
        if self.sandbox_tests:
            if self.sandbox_tmp is None:
                raise RuntimeError("sandboxed test runs need a scratch directory")
            env.update(TMPDIR=str(self.sandbox_tmp), HOME=str(self.sandbox_tmp))
            argv = sandbox_prefix([self.workspace_root, self.sandbox_tmp]) + untrusted_python_command(argv)
        try:
            proc = subprocess.run(
                argv,
                check=False,
                cwd=str(self.workspace_root),
                env=env,
                capture_output=True,
                text=True,
                timeout=self.test_timeout_seconds,
            )
            stdout = proc.stdout[:4096]
            stderr = proc.stderr[:4096]
            passed = proc.returncode == 0
            if diagnostic:
                phase = "DIAGNOSTIC_TESTS_EXECUTED"
            else:
                phase = "TESTS_PASSED" if passed else "TESTS_EXECUTED"
            result = {
                "status": "passed" if passed else "failed",
                "phase": phase,
                "exit_code": proc.returncode,
                "passed": passed,
                "stdout": stdout,
                "stderr": stderr,
                "output": (stdout + "\n" + stderr).strip()[:2048],
            }
            if self.keep_full_test_output:
                result["full_output_tail"] = (proc.stdout + "\n" + proc.stderr)[-16000:]
            return result
        except subprocess.TimeoutExpired:
            return {
                "status": "failed",
                "exit_code": -1,
                "passed": False,
                "error": f"Test command timed out after {self.test_timeout_seconds}s",
            }
        except (OSError, RuntimeError) as err:
            return {
                "status": "failed",
                "exit_code": -1,
                "passed": False,
                "error": str(err),
            }

    def _record_telemetry(
        self,
        name: str,
        arguments: Mapping[str, Any],
        output: dict[str, Any],
        elapsed_seconds: float,
        error_type: str | None,
    ) -> None:
        self._event_sequence += 1
        arguments_sha256 = _arguments_sha256(arguments)
        serialized = json.dumps(output, sort_keys=True)
        result_bytes = len(serialized.encode("utf-8"))
        files = output.get("files")
        result_item_count = len(files) if isinstance(files, list) else 0

        self.telemetry.append(
            ToolEvent(
                event_id=f"coding:{self.task_id}:{self._turn_index}:{self._event_sequence}",
                task_id=self.task_id,
                turn_index=self._turn_index,
                environment_id="coding_workspace",
                tool_name=name,
                arguments_sha256=arguments_sha256,
                result_bytes=result_bytes,
                result_proxy_tokens=len(serialized.split()),
                result_item_count=result_item_count,
                duration_ms=round(elapsed_seconds * 1000, 4),
                success=error_type is None and output.get("status") != "error",
                error_type=error_type or output.get("error_type"),
            )
        )


@dataclass(frozen=True)
class TurnDiagnostic:
    turn_index: int
    done_reason: str | None
    has_tool_call: bool
    tool_names: tuple[str, ...]
    prompt_tokens: int | None
    cached_tokens: int | None
    uncached_tokens: int | None
    output_tokens: int | None
    response_duration_ms: float
    has_thinking: bool
    stop_reason: str | None = None
    is_recovery: bool = False
    recovery_for: str | None = None
    tool_call_origins: tuple[str, ...] = ()


@dataclass(frozen=True)
class CodingAgentRun:
    task_id: str
    condition: str
    success: bool
    turns: int
    tool_calls: int
    failed_tool_calls: int
    modified_files: tuple[str, ...]
    input_tokens: int
    cached_tokens: int | None
    uncached_tokens: int | None
    output_tokens: int
    model_duration_ms: float
    wall_clock_ms: float
    tool_time_ms: float
    tool_events: tuple[ToolEvent, ...]
    turn_diagnostics: tuple[TurnDiagnostic, ...] = ()
    failure_reason: str | None = None
    task_output: str | None = None
    integrity_verified: bool = True
    telemetry_complete: bool = True
    cache_telemetry_complete: bool = True
    accessed_navigation_artifact: bool = False
    navigation_artifact_access_count: int = 0
    navigation_artifact_paths: tuple[str, ...] = ()
    repetition: int = 1
    attempt_id: str | None = None
    split: str = "holdout"
    effective_treatment: str | None = None
    recovery_attempts: int = 0
    native_tool_calls: int = 0
    content_json_tool_calls: int = 0
    envelope_tool_calls: int = 0
    first_catalog_read_turn: int | None = None
    distinct_files_read: tuple[str, ...] = ()
    localized_target_file: bool = False
    patch_applied_count: int = 0
    search_tool_calls: int = 0
    tokens_before_first_target_read: int | None = None
    first_target_read_turn: int | None = None
    valid_patch_submitted: bool = False
    execution_phase: str = "INITIAL"
    model: str = "qwen3:4b"
    model_digest: str | None = None
    adaptive_gate_state: str = "NORMAL"
    adaptive_gate_interventions: int = 0
    adaptive_gate_overhead_ms: float = 0.0
    adaptive_gate_strategy: str = "none"
    adaptive_gate_triggered: bool = False
    tool_reliability: str | None = None
    tool_call_repairs: int = 0
    blocked_repeat_calls: int = 0
    rejected_tool_calls: int = 0
    tool_error_categories: dict[str, int] = field(default_factory=dict)
    provider_errors_recovered: int = 0
    usage_upper_bound_tokens: int = 0
    early_stop_policy: str | None = None
    early_stop_reason: str | None = None
    test_feedback: str | None = None
    test_feedback_count: int = 0
    edit_guard: str | None = None
    edit_guard_reindented: int = 0
    edit_guard_rejected: int = 0
    localizer: dict[str, Any] | None = None


TOOL_PARAM_NAMES: dict[str, tuple[str, ...]] = {
    "list_files": ("directory",),
    "search_code": ("query", "path"),
    "read_file": ("path", "start_line", "end_line", "structured"),
    "replace_lines": ("path", "start_line", "end_line", "replacement", "expected_file_sha256"),
    "replace_lines_v2": ("path", "start_line", "end_line", "replacement", "file_ref"),
    "apply_patch": ("path", "target", "replacement", "start_line", "end_line", "expected_file_hash"),
    "run_tests": (),
}

TOOL_PARAM_SCHEMAS: dict[str, dict[str, Any]] = {
    "list_files": {
        "required": (),
        "allowed": {"directory": str},
    },
    "search_code": {
        "required": ("query",),
        "allowed": {"query": str, "path": str},
    },
    "read_file": {
        "required": ("path",),
        "allowed": {"path": str, "start_line": int, "end_line": int, "structured": bool},
    },
    "replace_lines": {
        "required": ("path", "start_line", "end_line", "replacement", "expected_file_sha256"),
        "allowed": {
            "path": str,
            "start_line": int,
            "end_line": int,
            "replacement": str,
            "expected_file_sha256": str,
        },
    },
    "replace_lines_v2": {
        "required": ("path", "start_line", "end_line", "replacement", "file_ref"),
        "allowed": {
            "path": str,
            "start_line": int,
            "end_line": int,
            "replacement": str,
            "file_ref": str,
        },
    },
    "apply_patch": {
        "required": ("path", "target", "replacement"),
        "allowed": {
            "path": str,
            "target": str,
            "replacement": str,
            "start_line": int,
            "end_line": int,
            "expected_file_hash": str,
        },
    },
    "run_tests": {
        "required": (),
        "allowed": {},
    },
}

EXAMPLE_OR_AMBIGUITY_PATTERN = re.compile(
    r"(?i)\b(?:for\s+example|e\.g\.|examples?|option\s+[0-9]+|alternative\s+[0-9]+|either\s+.*?\s+or)\b"
)


def _validate_tool_call_shape(
    name: str,
    args: Any,
    default_path: str | None = None,
    repair: bool = False,
) -> dict[str, Any] | None:
    """Validate tool name allowlist and parameter argument shapes prior to execution.

    Fails closed (returns None) on unknown names, missing required parameters,
    unrecognized extra parameters, or type mismatches (rejecting bool for int).

    With ``repair`` (Stage 11B tool reliability), a call that names a tool is kept
    even when its shape is wrong. ``ToolCallGuard`` then repairs it or returns a
    typed error to the model instead of silently discarding the call.
    """
    if repair:
        return _lenient_tool_call(name, args, default_path)
    if name not in TOOL_PARAM_SCHEMAS:
        return None
    if not isinstance(args, dict):
        return None

    spec = TOOL_PARAM_SCHEMAS[name]
    allowed: dict[str, type] = spec["allowed"]
    required: tuple[str, ...] = spec["required"]

    clean_args = dict(args)
    if name in ("apply_patch", "replace_lines", "replace_lines_v2") and "path" not in clean_args and default_path:
        clean_args["path"] = default_path

    # Check all required keys exist
    for req in required:
        if req not in clean_args:
            return None

    # Check no forbidden extra keys
    for k in clean_args:
        if k not in allowed:
            return None

    # Validate types and values
    for k, val in clean_args.items():
        expected_type = allowed[k]
        if expected_type is int:
            if type(val) is not int or isinstance(val, bool):
                return None
        elif expected_type is bool:
            if not isinstance(val, bool):
                return None
        elif expected_type is str:
            if not isinstance(val, str):
                return None
            if k in ("path", "query", "expected_file_sha256", "file_ref") and not val.strip():
                return None
            if k == "target" and not val:
                return None

    return {"name": name, "arguments": clean_args}


RELIABLE_TOOL_CONDITIONS = frozenset({"reliable_tools", "reliable_early_stop"})
EARLY_STOP_CONDITIONS = frozenset({
    "early_stop", "reliable_early_stop", "retry_early_stop", "feedback_early_stop",
    "guarded_early_stop", "guarded_feedback_early_stop", "early_stop_v2", "guarded_early_stop_v2",
})
# Stage 11E: revised stop rules (second patch allowed, rejected edits count as progress).
STOP_V2_CONDITIONS = frozenset({"early_stop_v2", "guarded_early_stop_v2"})
# Arms that allow one corrected patch after a failed test run (Stage 11B test feedback).
RETRY_CONDITIONS = frozenset({"retry_early_stop", "feedback_early_stop", "guarded_feedback_early_stop"})
TEST_FEEDBACK_CONDITIONS = frozenset({"feedback_early_stop", "guarded_feedback_early_stop"})
EDIT_GUARD_CONDITIONS = frozenset({"guarded_early_stop", "guarded_feedback_early_stop", "guarded_early_stop_v2"})

PROVIDER_ERROR_RECOVERY_PROMPT = (
    "Your previous response could not be used: the model runtime aborted it or could not parse its "
    "tool call. Reply with exactly one short tool call whose arguments are a single valid JSON object."
)
_RECOVERABLE_PROVIDER_ERRORS: tuple[tuple[re.Pattern[str], str], ...] = (
    (re.compile(r"tool[ _]?call|pars(e|ing)", re.IGNORECASE), "PROVIDER_TOOL_PARSE_ERROR"),
    (re.compile(r"repeat limit|prediction aborted", re.IGNORECASE), "PROVIDER_GENERATION_ABORTED"),
)


def _recoverable_provider_error(resp: Any) -> str | None:
    """Category of a non-200 Ollama response that the model can recover from by retrying, else None.

    Covers a tool call the runtime could not parse and a generation the runtime aborted
    (for example after a token-repetition loop). Other HTTP errors stay fail-closed.
    """
    if getattr(resp, "status_code", None) != 500:
        return None
    try:
        body = resp.text[:2000]
    except (AttributeError, UnicodeDecodeError):
        return None
    for pattern, category in _RECOVERABLE_PROVIDER_ERRORS:
        if pattern.search(body):
            return category
    return None


def _lenient_tool_call(name: Any, args: Any, default_path: str | None) -> dict[str, Any] | None:
    if not isinstance(name, str) or not name.strip():
        return None
    if isinstance(args, str):
        try:
            args = json.loads(args) if args.strip() else {}
        except json.JSONDecodeError:
            args = {}
    clean_args = dict(args) if isinstance(args, Mapping) else {}
    canonical = canonical_tool_name(name, TOOL_PARAM_SCHEMAS)
    if (
        canonical in ("apply_patch", "replace_lines", "replace_lines_v2")
        and default_path
        and not any(k in clean_args for k in ("path", *ARGUMENT_ALIASES["path"]))
    ):
        clean_args["path"] = default_path
    return {"name": name, "arguments": clean_args}


def _extract_pythonic_calls(
    text: str, default_path: str | None = None, repair: bool = False
) -> list[dict[str, Any]]:
    """Extract and validate Python function call syntax for allowlisted tools on a single standalone command.

    Fails closed if the text contains illustrative prose, example indicators,
    ambiguous alternative proposals, non-standalone lines, or invalid argument shapes.
    """
    clean = text.strip()
    if not clean or EXAMPLE_OR_AMBIGUITY_PATTERN.search(clean):
        return []

    # Check if text starts with an allowlisted tool call (standalone or bullet)
    m = re.match(
        r"^(?:[-*]\s+)?(apply_patch|replace_lines|replace_lines_v2|read_file|search_code|list_files|run_tests)\s*\(",
        clean,
    )
    if not m:
        return []

    # Strip leading bullet if present
    call_expr = clean
    if clean.startswith(("-", "*")):
        call_expr = re.sub(r"^[-*]\s+", "", clean)

    # Strip optional trailing semicolon
    call_expr = call_expr.rstrip(";").strip()

    try:
        parsed = ast.parse(call_expr, mode="eval")
        if isinstance(parsed.body, ast.Call) and isinstance(parsed.body.func, ast.Name):
            name = parsed.body.func.id
            if name in TOOL_PARAM_SCHEMAS:
                param_names = TOOL_PARAM_NAMES[name]
                args: dict[str, Any] = {}
                for idx, arg_node in enumerate(parsed.body.args):
                    if idx < len(param_names):
                        args[param_names[idx]] = ast.literal_eval(arg_node)
                    else:
                        return []
                for kw in parsed.body.keywords:
                    if kw.arg:
                        args[kw.arg] = ast.literal_eval(kw.value)
                validated = _validate_tool_call_shape(name, args, default_path=default_path, repair=repair)
                if validated is not None:
                    return [{"function": validated}]
    except (SyntaxError, ValueError, TypeError, AttributeError) as err:
        logger.debug("Failed parsing pythonic call %s: %s", call_expr, err)

    return []


def _extract_tool_calls(
    msg: dict[str, Any],
    default_path: str | None = None,
    *,
    include_origin: bool = False,
    repair: bool = False,
) -> list[dict[str, Any]]:
    """Extract tool calls from native Ollama message or delimited explicit fallbacks only.

    Fails closed for illustrative prose, quoted examples, ambiguous alternatives,
    unmarked snippets in surrounding prose, multiple candidate blocks, and content inside thinking blocks.
    Strictly validates allowlisted name and argument shape prior to returning.
    """
    raw_calls = msg.get("tool_calls")
    if raw_calls:
        if not isinstance(raw_calls, (list, tuple)):
            return []
        parsed_calls: list[dict[str, Any]] = []
        for tc in raw_calls:
            if not isinstance(tc, dict):
                return []
            fn = tc.get("function")
            if not isinstance(fn, dict):
                return []
            name = fn.get("name")
            if not isinstance(name, str):
                return []
            args = fn.get("arguments", {})
            if isinstance(args, str):
                try:
                    args = json.loads(args)
                except (json.JSONDecodeError, TypeError, ValueError):
                    return []
            validated = _validate_tool_call_shape(name, args, default_path=default_path, repair=repair)
            if validated is None:
                return []
            call_entry: dict[str, Any] = {
                "id": tc.get("id", "call"),
                "function": validated,
            }
            if include_origin:
                call_entry["origin"] = "native_ollama"
            parsed_calls.append(call_entry)
        return parsed_calls

    content = msg.get("content", "")
    if not content or not isinstance(content, str):
        return []

    # 1. Strip all thinking blocks (<think>...</think> or unclosed <think>...)
    clean_content = re.sub(r"<think>.*?(?:</think>|$)", "", content, flags=re.DOTALL).strip()
    if not clean_content:
        return []

    # 2. Check for ambiguous alternative options or example indicators across entire content
    if EXAMPLE_OR_AMBIGUITY_PATTERN.search(clean_content):
        return []

    # 3. Locate all candidate envelopes
    # XML tags: <tool_call>...</tool_call> (or unclosed at end)
    tag_matches = list(re.finditer(r"<tool_call>\s*(.*?)(?:</tool_call>|$)", clean_content, re.DOTALL))
    # Code fences: ```tool_call ... ``` (or unclosed at end)
    fence_matches = list(re.finditer(r"```tool_call\s*\n(.*?)(?:\n\s*```|$)", clean_content, re.DOTALL))

    total_candidates = len(tag_matches) + len(fence_matches)

    # Multiple conflicting candidate blocks must fail closed
    if total_candidates > 1:
        return []

    # No approved delimited candidate envelope exists; check if entire content is an unadorned native JSON tool call
    if total_candidates == 0:
        if clean_content.startswith("{") and clean_content.endswith("}"):
            top_data: Any = None
            try:
                top_data = json.loads(clean_content)
            except (json.JSONDecodeError, ValueError, TypeError):
                top_data = None
            if isinstance(top_data, dict) and top_data.get("name") in TOOL_PARAM_SCHEMAS:
                name = str(top_data["name"])
                args = top_data.get("arguments", {})
                if isinstance(args, str):
                    try:
                        args = json.loads(args)
                    except (json.JSONDecodeError, TypeError, ValueError):
                        args = {}
                validated = _validate_tool_call_shape(name, args, default_path=default_path, repair=repair)
                if validated is not None:
                    res = {"id": "call", "function": validated}
                    if include_origin:
                        res["origin"] = "content_json"
                    return [res]
        return []

    # Exactly one candidate block exists
    m = tag_matches[0] if tag_matches else fence_matches[0]
    block_start, block_end = m.start(), m.end()

    # Verify surrounding prose contains no command-looking snippets or inline JSON
    outside_text = (clean_content[:block_start] + " " + clean_content[block_end:]).strip()
    if outside_text:
        if EXAMPLE_OR_AMBIGUITY_PATTERN.search(outside_text):
            return []
        if re.search(r"\b(apply_patch|replace_lines|replace_lines_v2|read_file|search_code|list_files|run_tests)\s*\(", outside_text):
            return []
        if re.search(r"\{[^{}]*\"(?:path|target|query|directory)\"[^{}]*\}", outside_text):
            return []

    block_inner = m.group(1).strip()
    if not block_inner:
        return []

    # Try parsing block content as JSON
    data: Any = None
    try:
        data = json.loads(block_inner)
    except (json.JSONDecodeError, TypeError, ValueError):
        start = block_inner.find("{")
        if start >= 0:
            depth = 0
            in_q = False
            esc = False
            end = -1
            for idx, c in enumerate(block_inner[start:], start=start):
                if esc:
                    esc = False
                    continue
                if c == "\\" and in_q:
                    esc = True
                    continue
                if c == '"':
                    in_q = not in_q
                    continue
                if in_q:
                    continue
                if c == "{":
                    depth += 1
                elif c == "}":
                    depth -= 1
                    if depth == 0:
                        end = idx + 1
                        break
            if end > 0:
                try:
                    data = json.loads(block_inner[start:end])
                except (json.JSONDecodeError, ValueError, TypeError):
                    data = None

    if isinstance(data, dict):
        if data.get("name") in TOOL_PARAM_SCHEMAS:
            name = data["name"]
            args = data.get("arguments", {})
            validated = _validate_tool_call_shape(name, args, default_path=default_path, repair=repair)
            if validated is not None:
                res = {"id": "call", "function": validated}
                if include_origin:
                    res["origin"] = "text_envelope"
                return [res]
        elif "path" in data and "target" in data and "replacement" in data:
            validated = _validate_tool_call_shape("apply_patch", data, default_path=default_path, repair=repair)
            if validated is not None:
                res = {"id": "call", "function": validated}
                if include_origin:
                    res["origin"] = "text_envelope"
                return [res]
        elif "target" in data and "replacement" in data and default_path:
            data["path"] = default_path
            validated = _validate_tool_call_shape("apply_patch", data, default_path=default_path, repair=repair)
            if validated is not None:
                res = {"id": "call", "function": validated}
                if include_origin:
                    res["origin"] = "text_envelope"
                return [res]
        elif "start_line" in data and "end_line" in data and "replacement" in data and "expected_file_sha256" in data:
            if "path" not in data and default_path:
                data["path"] = default_path
            validated = _validate_tool_call_shape("replace_lines", data, default_path=default_path, repair=repair)
            if validated is not None:
                res = {"id": "call", "function": validated}
                if include_origin:
                    res["origin"] = "text_envelope"
                return [res]
        elif "start_line" in data and "end_line" in data and "replacement" in data and "file_ref" in data:
            if "path" not in data and default_path:
                data["path"] = default_path
            validated = _validate_tool_call_shape("replace_lines_v2", data, default_path=default_path, repair=repair)
            if validated is not None:
                res = {"id": "call", "function": validated}
                if include_origin:
                    res["origin"] = "text_envelope"
                return [res]
        return []

    # Try parsing block content as Pythonic call
    py_calls = _extract_pythonic_calls(block_inner, default_path=default_path, repair=repair)
    if py_calls:
        res = {"id": "call", "function": py_calls[0]["function"]}
        if include_origin:
            res["origin"] = "text_envelope"
        return [res]

    return []


class CodingAgentModelAdapter:
    """Model-agnostic communication adapter for local coding agents using Ollama."""

    def __init__(
        self,
        config: OllamaAgentConfig,
        *,
        http_client: httpx2.Client | None = None,
    ) -> None:
        self.config = config
        self.spec = config.model_spec or resolve_model_spec(config.model)
        self._own_client = http_client is None
        self.client = http_client or httpx2.Client(
            base_url=config.endpoint,
            timeout=config.timeout_seconds,
        )

    def close(self) -> None:
        if self._own_client:
            self.client.close()

    def verify_runtime_environment(self) -> dict[str, Any]:
        """Verify model presence, runtime provider version, and digest consistency."""
        if not self.config.allow_local_inference:
            return {"verified": True, "mode": "mock_or_offline"}

        # 1. Check provider version
        try:
            v_resp = self.client.get("/api/version", timeout=5.0)
            v_data = v_resp.json() if v_resp.status_code == 200 else {}
            runtime_version = v_data.get("version", "unknown")
        except (httpx2.HTTPError, OSError, ValueError):
            runtime_version = "unreachable"

        # 2. Check model presence via /api/tags
        try:
            t_resp = self.client.get("/api/tags", timeout=5.0)
            if t_resp.status_code != 200:
                raise ModelRuntimeError(f"Failed to query Ollama tags (HTTP {t_resp.status_code})")
            models_list = t_resp.json().get("models", [])
            matched = None
            target_name = self.config.model
            for m in models_list:
                name = m.get("name", "")
                is_exact = name == target_name
                is_prefix = (":" not in target_name and name.startswith(f"{target_name}:"))
                same_family = name.split(":")[0] == target_name.split(":")[0]
                if (is_exact or same_family) and (is_exact or is_prefix):
                    matched = m
                    break
            if matched is None:
                raise ModelNotInstalledError(
                    f"Model '{self.config.model}' is not installed in local Ollama. Run: ollama pull {self.config.model}"
                )
            actual_digest = str(matched.get("digest", ""))
        except ModelRuntimeError:
            raise
        except Exception as err:
            raise ModelRuntimeError(f"Could not connect to Ollama runtime at {self.config.endpoint}: {err}") from err

        # 3. Check digest match if pinned
        expected_digest = self.config.pinned_digest or self.spec.digest
        if expected_digest:
            clean_actual = actual_digest.removeprefix("sha256:")
            clean_expected = expected_digest.removeprefix("sha256:")
            if not clean_actual.startswith(clean_expected) and not clean_expected.startswith(clean_actual):
                raise ModelDigestMismatchError(
                    f"Model '{self.config.model}' digest mismatch! Expected {clean_expected[:12]}..., got {clean_actual[:12]}..."
                )

        return {
            "verified": True,
            "model": self.config.model,
            "digest": actual_digest,
            "runtime_version": runtime_version,
            "context_window": self.spec.context_window,
        }

    def chat(
        self,
        messages: list[dict[str, Any]],
        tools: Sequence[dict[str, Any]],
        timeout_seconds: float,
        *,
        default_path: str = "",
        response_format: dict[str, Any] | None = None,
        context_tokens: int | None = None,
        require_full_context: bool = False,
    ) -> ModelResponse:
        """Execute a single-turn chat completion with tool-calling support."""
        payload: dict[str, Any] = {
            "model": self.config.model,
            "messages": messages,
            "tools": list(tools),
            "stream": False,
            "options": {
                "temperature": self.config.temperature,
                "num_predict": self.config.max_tokens,
            },
        }
        if self.config.think is not None:
            payload["think"] = self.config.think
        if response_format is not None:
            payload["format"] = response_format
        if context_tokens is not None:
            payload["options"]["num_ctx"] = context_tokens
        if require_full_context:
            payload["truncate"] = False
            payload["shift"] = False

        call_start = time.perf_counter()
        resp = self.client.post("/api/chat", json=payload, timeout=timeout_seconds)
        call_dur_ms = (time.perf_counter() - call_start) * 1000.0

        if resp.status_code != 200:
            raise ModelRuntimeError(f"Ollama returned HTTP status {resp.status_code}: {resp.text[:200]}")

        data = resp.json()
        prompt_eval = data.get("prompt_eval_count")
        cached_eval = data.get("prompt_eval_cached_count")
        eval_count = data.get("eval_count")
        total_dur = data.get("total_duration")
        done_reason = data.get("done_reason")

        model_dur_ms = (
            float(total_dur) / 1_000_000.0
            if isinstance(total_dur, (int, float)) and total_dur >= 0
            else call_dur_ms
        )
        uncached_eval = (
            max(0, prompt_eval - cached_eval)
            if (isinstance(prompt_eval, int) and isinstance(cached_eval, int))
            else None
        )

        msg = data.get("message", {})
        content = msg.get("content", "") or ""
        tool_calls = _extract_tool_calls(
            msg,
            default_path=default_path,
            include_origin=True,
            repair=bool(self.config.tool_reliability),
        )
        has_thinking = bool(msg.get("thinking")) or ("<think>" in content)

        return ModelResponse(
            raw_message=msg,
            content=content,
            tool_calls=tuple(tool_calls),
            prompt_tokens=prompt_eval,
            cached_tokens=cached_eval,
            uncached_tokens=uncached_eval,
            output_tokens=eval_count,
            duration_ms=round(call_dur_ms, 2),
            model_duration_ms=round(model_dur_ms, 2),
            done_reason=done_reason,
            has_thinking=has_thinking,
            status_code=resp.status_code,
            done=data.get("done"),
        )


class OllamaTargetAgent:
    """Target coding agent using local Ollama model with bounded multi-turn tool calling."""

    def __init__(
        self,
        config: OllamaAgentConfig,
        *,
        http_client: httpx2.Client | None = None,
        adapter: CodingAgentModelAdapter | None = None,
    ):
        if not config.allow_local_inference and http_client is None and adapter is None:
            raise PermissionError(
                "Local inference requires explicit authorization via allow_local_inference=True"
            )
        self.config = config
        self._owns_client = http_client is None and adapter is None
        self.client = http_client or (adapter.client if adapter else httpx2.Client(
            base_url=config.endpoint,
            timeout=config.timeout_seconds,
        ))
        self.adapter = adapter or CodingAgentModelAdapter(config, http_client=self.client)

    def close(self) -> None:
        if self._owns_client:
            self.client.close()
        self.adapter.close()

    def verify_runtime_environment(self) -> dict[str, Any]:
        """Verify model availability, provider runtime version, and digest consistency."""
        return self.adapter.verify_runtime_environment()

    def __enter__(self) -> Self:
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc_val: BaseException | None,
        exc_tb: object,
    ) -> None:
        self.close()

    def run_task(
        self,
        *,
        task_id: str,
        issue_description: str,
        test_command: Sequence[str],
        workspace: Path,
        condition: str = "baseline",
        target_file: str | None = None,
        deadline: float | None = None,
        allowed_source_prefixes: Sequence[str] | None = None,
        trusted_test_source: Path | None = None,
        sealed_grader: Callable[[Path], str] | None = None,
        sandbox_tests: bool = False,
        max_read_lines: int | None = None,
        context_guard_tokens: int | None = None,
        repetition: int = 1,
        attempt_id: str | None = None,
        split: str = "holdout",
        effective_treatment: str | None = None,
        max_tokens_budget: int | None = None,
        max_context_tokens_per_turn: int | None = None,
        max_compute_cost_usd: Decimal | None = None,
        compute_rate: Decimal | None = None,
        max_turns_budget: int | None = None,
        system_prompt: str | None = None,
        user_prompt_template: str | None = None,
        active_static_user_prompt_template: str | None = None,
        prompt_control_user_prompt_template: str | None = None,
        condition_prompts: Mapping[str, Mapping[str, Any]] | None = None,
        adaptive_gate_strategy: str | None = None,
    ) -> CodingAgentRun:
        if max_context_tokens_per_turn is not None and (
            type(max_context_tokens_per_turn) is not int
            or max_context_tokens_per_turn <= 0
            or max_tokens_budget is None
        ):
            raise ValueError("A context reservation requires a positive context size and a token budget")

        start_wall = time.perf_counter()
        tool_events: list[ToolEvent] = []
        turn_diagnostics: list[TurnDiagnostic] = []
        initial_manifest = compute_workspace_manifest(workspace)

        is_structured_v2_condition = (
            condition == "structured_v2_editing"
            or self.config.editing_tool_mode == "structured_v2"
        )
        is_structured_condition = (
            condition == "structured_editing"
            or self.config.editing_tool_mode == "structured"
        )
        is_legacy_condition = (
            condition == "legacy_editing"
            or self.config.editing_tool_mode == "legacy"
        )

        structured_read_enabled = (
            self.config.structured_read
            or is_structured_condition
            or is_structured_v2_condition
        )

        if adaptive_gate_strategy is not None:
            resolved_gate_strategy = adaptive_gate_strategy
        elif condition == "minimal_error_hint":
            resolved_gate_strategy = "minimal_error_hint"
        elif condition == "cheap_symbol_lookup":
            resolved_gate_strategy = "cheap_symbol_lookup"
        elif condition in ("adaptive_contextual_retrieval", "contextual_retrieval"):
            resolved_gate_strategy = "deterministic_contextual_retrieval"
        else:
            resolved_gate_strategy = "none"

        adaptive_gate = AdaptiveNavigationGate(
            workspace_root=workspace,
            strategy=resolved_gate_strategy,
            task_description=issue_description,
        )

        executor = CodingToolExecutor(
            workspace,
            test_command,
            task_id=task_id,
            telemetry=tool_events,
            allowed_source_prefixes=allowed_source_prefixes,
            trusted_test_source=trusted_test_source,
            require_modifications_for_tests=True,
            structured_read=structured_read_enabled,
            allow_diagnostic_test_before_patch=self.config.allow_diagnostic_test,
        )

        if is_structured_v2_condition:
            active_tools = [
                s for s in CODING_TOOL_SCHEMAS
                if s["function"]["name"] not in ("apply_patch", "replace_lines")
            ]
        elif is_structured_condition:
            active_tools = [
                s for s in CODING_TOOL_SCHEMAS
                if s["function"]["name"] not in ("apply_patch", "replace_lines_v2")
            ]
        elif is_legacy_condition:
            active_tools = [
                s for s in CODING_TOOL_SCHEMAS
                if s["function"]["name"] not in ("replace_lines", "replace_lines_v2")
            ]
        else:
            active_tools = [
                s for s in CODING_TOOL_SCHEMAS
                if s["function"]["name"] not in ("replace_lines", "replace_lines_v2")
            ]

        early_monitor: AttemptMonitor | None = None
        if self.config.early_stop or condition in EARLY_STOP_CONDITIONS:
            early_monitor = AttemptMonitor(
                stop_policy_v2() if condition in STOP_V2_CONDITIONS
                else StopPolicy(max_failed_verifications=2) if condition in RETRY_CONDITIONS
                else StopPolicy()
            )
        early_stop_reason: str | None = None
        test_feedback_enabled = condition in TEST_FEEDBACK_CONDITIONS
        test_feedback_count = 0
        executor.keep_full_test_output = test_feedback_enabled
        executor.sandbox_tests = sandbox_tests
        executor.max_read_lines = max_read_lines
        sandbox_scratch = tempfile.TemporaryDirectory(prefix="aurolio-sandbox-") if sandbox_tests else None
        executor.sandbox_tmp = Path(sandbox_scratch.name) if sandbox_scratch is not None else None
        executor.edit_guard = condition in EDIT_GUARD_CONDITIONS

        reliability_guard: ToolCallGuard | None = None
        if self.config.tool_reliability or condition in RELIABLE_TOOL_CONDITIONS:
            reliability_guard = ToolCallGuard(
                coding_tool_specs(s["function"]["name"] for s in active_tools),
                workspace_root=workspace,
            )

        if condition_prompts and condition in condition_prompts:
            arm_spec = condition_prompts[condition]
            active_sys_prompt = arm_spec.get("system_prompt") or system_prompt or self.config.system_prompt or CODING_AGENT_SYSTEM_PROMPT
            tmpl = arm_spec.get("user_prompt_template") or user_prompt_template or BASELINE_USER_PROMPT_TEMPLATE
            user_prompt = tmpl.format(
                task_id=task_id,
                issue_description=issue_description,
                test_command=" ".join(test_command),
            )
        elif is_structured_v2_condition:
            active_sys_prompt = system_prompt or self.config.system_prompt or STAGE8B2_STRUCTURED_V2_SYSTEM_PROMPT
            tmpl = user_prompt_template or STAGE8B2_STRUCTURED_V2_USER_PROMPT_TEMPLATE
            user_prompt = tmpl.format(
                task_id=task_id,
                issue_description=issue_description,
                test_command=" ".join(test_command),
            )
        elif is_structured_condition:
            active_sys_prompt = system_prompt or self.config.system_prompt or STAGE8B2_STRUCTURED_V1_SYSTEM_PROMPT
            tmpl = user_prompt_template or STAGE8B2_STRUCTURED_V1_USER_PROMPT_TEMPLATE
            user_prompt = tmpl.format(
                task_id=task_id,
                issue_description=issue_description,
                test_command=" ".join(test_command),
            )
        elif is_legacy_condition:
            active_sys_prompt = system_prompt or self.config.system_prompt or STAGE8B2_LEGACY_SYSTEM_PROMPT
            tmpl = user_prompt_template or STAGE8B2_LEGACY_USER_PROMPT_TEMPLATE
            user_prompt = tmpl.format(
                task_id=task_id,
                issue_description=issue_description,
                test_command=" ".join(test_command),
            )
        elif condition in ("active_static", "active_static_catalog"):
            active_sys_prompt = system_prompt or self.config.system_prompt or CODING_AGENT_SYSTEM_PROMPT
            tmpl = active_static_user_prompt_template or ACTIVE_STATIC_USER_PROMPT_TEMPLATE
            user_prompt = tmpl.format(
                task_id=task_id,
                issue_description=issue_description,
                test_command=" ".join(test_command),
            )
        elif condition in ("prompt_control", "prompt_control_catalog"):
            active_sys_prompt = system_prompt or self.config.system_prompt or CODING_AGENT_SYSTEM_PROMPT
            tmpl = prompt_control_user_prompt_template or PROMPT_CONTROL_USER_PROMPT_TEMPLATE
            user_prompt = tmpl.format(
                task_id=task_id,
                issue_description=issue_description,
                test_command=" ".join(test_command),
            )
        elif condition in ("search_first_control", "search_first"):
            active_sys_prompt = system_prompt or self.config.system_prompt or STAGE9B_SYSTEM_PROMPT
            tmpl = user_prompt_template or STAGE9B_SEARCH_FIRST_USER_PROMPT_TEMPLATE
            user_prompt = tmpl.format(
                task_id=task_id,
                issue_description=issue_description,
                test_command=" ".join(test_command),
            )
        else:
            active_sys_prompt = system_prompt or self.config.system_prompt or CODING_AGENT_SYSTEM_PROMPT
            tmpl = user_prompt_template or BASELINE_USER_PROMPT_TEMPLATE
            user_prompt = tmpl.format(
                task_id=task_id,
                issue_description=issue_description,
                test_command=" ".join(test_command),
            )

        validate_arm_prompt_consistency(condition, active_tools, active_sys_prompt, user_prompt)

        messages: list[dict[str, Any]] = [
            {"role": "system", "content": active_sys_prompt},
            {"role": "user", "content": user_prompt},
        ]

        total_input_tokens = 0
        total_cached_tokens = 0
        total_output_tokens = 0
        total_model_duration_ms = 0.0
        total_tool_calls = 0
        total_native_tool_calls = 0
        total_content_json_tool_calls = 0
        total_envelope_tool_calls = 0
        failed_tool_calls = 0
        turn = 0
        concluded = False
        tests_passed = False
        total_recovery_attempts = 0
        provider_errors_recovered = 0
        last_prompt_eval: int | None = None
        usage_upper_bound_tokens = 0
        truncation_recovery_count = 0
        no_tool_recovery_count = 0
        consecutive_invalid_tool_calls = 0
        failure_reason: str | None = None
        last_read_path: str | None = None
        telemetry_complete = True
        cache_telemetry_complete = True
        accessed_navigation_artifact = False
        navigation_artifact_access_count = 0
        navigation_artifact_paths: set[str] = set()
        first_catalog_read_turn: int | None = None
        distinct_files_read: set[str] = set()
        localized_target_file = False
        patch_applied_count = 0
        search_tool_calls = 0
        execution_phase = "INITIAL"
        valid_patch_submitted = False
        first_target_read_turn: int | None = None
        tokens_before_first_target_read: int | None = None

        effective_max_turns = self.config.max_turns
        if max_turns_budget is not None and max_turns_budget < effective_max_turns:
            effective_max_turns = max(1, max_turns_budget)

        while turn < effective_max_turns and not concluded:
            if early_monitor is not None and turn > 0:
                early_stop_reason = early_monitor.end_turn()
                if early_stop_reason is not None:
                    break
            if (
                context_guard_tokens is not None
                and last_prompt_eval is not None
                and last_prompt_eval > context_guard_tokens
            ):
                # Stage 11D: the next prompt could overflow the context window and be truncated
                # silently; end the attempt instead. Grading still runs on the final state.
                early_stop_reason = "context_budget_exhausted"
                break
            if deadline is not None:
                remaining_sec = deadline - time.perf_counter()
                if remaining_sec <= 0:
                    failure_reason = "deadline_exceeded"
                    break
                call_timeout = min(self.config.timeout_seconds, remaining_sec)
            else:
                call_timeout = self.config.timeout_seconds

            num_predict = self.config.max_tokens
            options = {"temperature": self.config.temperature, "num_predict": num_predict}
            if max_context_tokens_per_turn is not None and max_tokens_budget is not None:
                # Reserve the full provider context window before requesting output.
                output_budget = (
                    max_tokens_budget - total_input_tokens - total_output_tokens
                    - max_context_tokens_per_turn
                )
                if output_budget <= 0:
                    failure_reason = "token_budget_exceeded"
                    break
                num_predict = min(num_predict, output_budget) if num_predict > 0 else output_budget
                options.update(num_ctx=max_context_tokens_per_turn, num_predict=num_predict)

            turn += 1
            executor.set_turn(turn)

            payload: dict[str, Any] = {
                "model": self.config.model,
                "messages": messages,
                "tools": active_tools,
                "stream": False,
                "options": options,
            }
            if self.config.think is not None:
                payload["think"] = self.config.think

            call_start = time.perf_counter()
            try:
                resp = self.client.post("/api/chat", json=payload, timeout=call_timeout)
                provider_error = (
                    _recoverable_provider_error(resp)
                    if resp.status_code != 200
                    and (reliability_guard is not None or early_monitor is not None)
                    and max_context_tokens_per_turn is not None
                    else None
                )
                if reliability_guard is None and provider_error != "PROVIDER_GENERATION_ABORTED":
                    provider_error = None
                if provider_error is not None:
                    # Stage 11B: the runtime aborted the generation or could not parse the model's
                    # tool call. Treat it as an invalid tool call, charge the full reserved context
                    # window as an upper bound on the unreported usage, and ask for one short call.
                    usage_upper_bound_tokens += max_context_tokens_per_turn
                    total_input_tokens += max_context_tokens_per_turn
                    failed_tool_calls += 1
                    consecutive_invalid_tool_calls += 1
                    total_recovery_attempts += 1
                    if reliability_guard is not None:
                        reliability_guard.stats.errors[provider_error] += 1
                    turn_diagnostics.append(
                        TurnDiagnostic(
                            turn_index=turn,
                            done_reason=None,
                            has_tool_call=False,
                            tool_names=(),
                            prompt_tokens=max_context_tokens_per_turn,
                            cached_tokens=None,
                            uncached_tokens=None,
                            output_tokens=0,
                            response_duration_ms=round((time.perf_counter() - call_start) * 1000.0, 2),
                            has_thinking=False,
                            stop_reason=provider_error.lower(),
                            is_recovery=True,
                            recovery_for=provider_error.lower(),
                        )
                    )
                    if (
                        early_monitor is not None
                        and provider_error == "PROVIDER_GENERATION_ABORTED"
                        and early_monitor.observe_generation_abort() is not None
                    ):
                        early_stop_reason = early_monitor.stop_reason
                        break
                    if consecutive_invalid_tool_calls >= self.config.max_invalid_arg_recoveries:
                        failure_reason = "invalid_tool_arguments"
                        break
                    provider_errors_recovered += 1
                    messages.append({"role": "user", "content": PROVIDER_ERROR_RECOVERY_PROMPT})
                    continue
                if resp.status_code != 200:
                    if max_context_tokens_per_turn is not None:
                        telemetry_complete = False
                    failure_reason = f"ollama_http_{resp.status_code}"
                    turn_diagnostics.append(
                        TurnDiagnostic(
                            turn_index=turn,
                            done_reason=None,
                            has_tool_call=False,
                            tool_names=(),
                            prompt_tokens=None,
                            cached_tokens=None,
                            uncached_tokens=None,
                            output_tokens=None,
                            response_duration_ms=round((time.perf_counter() - call_start) * 1000.0, 2),
                            has_thinking=False,
                            stop_reason=f"http_{resp.status_code}",
                        )
                    )
                    break
                data = resp.json()
            except (httpx2.HTTPError, OSError, ValueError) as err:
                if max_context_tokens_per_turn is not None:
                    telemetry_complete = False
                if deadline is not None and time.perf_counter() >= deadline:
                    failure_reason = "deadline_exceeded"
                    stop_reason = "deadline_exceeded"
                elif isinstance(err, httpx2.TimeoutException):
                    failure_reason = "timeout_exceeded"
                    stop_reason = "timeout_exceeded"
                else:
                    failure_reason = f"ollama_request_failed:{type(err).__name__}"
                    stop_reason = "network_or_io_error"
                turn_diagnostics.append(
                    TurnDiagnostic(
                        turn_index=turn,
                        done_reason=None,
                        has_tool_call=False,
                        tool_names=(),
                        prompt_tokens=None,
                        cached_tokens=None,
                        uncached_tokens=None,
                        output_tokens=None,
                        response_duration_ms=round((time.perf_counter() - call_start) * 1000.0, 2),
                        has_thinking=False,
                        stop_reason=stop_reason,
                    )
                )
                break

            call_dur_ms = (time.perf_counter() - call_start) * 1000.0

            # Parse provider telemetry before handling tool output.
            reserve_context = max_context_tokens_per_turn is not None
            if reserve_context and not isinstance(data, dict):
                data = {}
            prompt_eval = data.get("prompt_eval_count")
            cached_eval = data.get("prompt_eval_cached_count")
            eval_count = data.get("eval_count")
            total_dur = data.get("total_duration")
            done_reason = data.get("done_reason")

            if (
                not isinstance(prompt_eval, int) or prompt_eval < 0
                or (reserve_context and type(prompt_eval) is not int)
            ):
                telemetry_complete = False
            else:
                total_input_tokens += prompt_eval

            if (
                not isinstance(eval_count, int) or eval_count < 0
                or (reserve_context and type(eval_count) is not int)
            ):
                telemetry_complete = False
            else:
                total_output_tokens += eval_count

            if isinstance(prompt_eval, int) and prompt_eval >= 0:
                last_prompt_eval = prompt_eval
            if isinstance(cached_eval, int) and cached_eval >= 0:
                total_cached_tokens += cached_eval
            else:
                cache_telemetry_complete = False

            if isinstance(total_dur, (int, float)) and total_dur >= 0:
                total_model_duration_ms += float(total_dur) / 1_000_000.0
            else:
                total_model_duration_ms += call_dur_ms

            uncached_eval = (
                max(0, prompt_eval - cached_eval)
                if (
                    isinstance(prompt_eval, int)
                    and prompt_eval >= 0
                    and isinstance(cached_eval, int)
                    and cached_eval >= 0
                )
                else None
            )

            msg = data.get("message", {})
            if max_context_tokens_per_turn is not None and (
                not telemetry_complete
                or prompt_eval > max_context_tokens_per_turn
                or eval_count > num_predict
                or not isinstance(msg, dict)
                or not isinstance(msg.get("content", ""), str)
            ):
                telemetry_complete = False
                failure_reason = "token_budget_unverified"
                turn_diagnostics.append(
                    TurnDiagnostic(
                        turn_index=turn, done_reason=done_reason, has_tool_call=False,
                        tool_names=(), prompt_tokens=prompt_eval, cached_tokens=cached_eval,
                        uncached_tokens=uncached_eval, output_tokens=eval_count,
                        response_duration_ms=round(call_dur_ms, 2), has_thinking=False,
                        stop_reason=failure_reason,
                    )
                )
                break

            tool_calls = _extract_tool_calls(
                msg,
                default_path=last_read_path,
                include_origin=True,
                repair=reliability_guard is not None,
            )
            if self.config.recovery_policy_version != "legacy" and len(tool_calls) > 1:
                seen_calls: set[tuple[str, str]] = set()
                deduped_tool_calls: list[dict[str, Any]] = []
                for tc in tool_calls:
                    func = tc.get("function", {})
                    call_name = func.get("name", "")
                    raw_args = func.get("arguments", {})
                    args_key = json.dumps(raw_args, sort_keys=True) if isinstance(raw_args, dict) else str(raw_args)
                    sig = (call_name, args_key)
                    if sig not in seen_calls:
                        seen_calls.add(sig)
                        deduped_tool_calls.append(tc)
                tool_calls = deduped_tool_calls
            tool_names = tuple(tc.get("function", {}).get("name", "") for tc in tool_calls)
            turn_origins = tuple(str(tc.get("origin", "unknown")) for tc in tool_calls)
            has_thinking = bool(msg.get("thinking")) or ("<think>" in msg.get("content", ""))

            # Keep the recorded total when a provider reports an overrun.
            if max_tokens_budget is not None and total_input_tokens + total_output_tokens > max_tokens_budget:
                failure_reason = "token_budget_exceeded"
                turn_diagnostics.append(
                    TurnDiagnostic(
                        turn_index=turn,
                        done_reason=done_reason,
                        has_tool_call=bool(tool_calls),
                        tool_names=tool_names,
                        prompt_tokens=prompt_eval,
                        cached_tokens=cached_eval,
                        uncached_tokens=uncached_eval,
                        output_tokens=eval_count,
                        response_duration_ms=round(call_dur_ms, 2),
                        has_thinking=has_thinking,
                        stop_reason=failure_reason,
                        tool_call_origins=turn_origins,
                    )
                )
                break

            # Enforce intra-attempt cumulative compute cost budget
            if max_compute_cost_usd is not None and compute_rate is not None:
                elapsed_sec = time.perf_counter() - start_wall
                current_cost = (Decimal(str(elapsed_sec)) / Decimal(3600)) * compute_rate
                if current_cost > max_compute_cost_usd:
                    failure_reason = "compute_budget_exceeded"
                    turn_diagnostics.append(
                        TurnDiagnostic(
                            turn_index=turn,
                            done_reason=done_reason,
                            has_tool_call=bool(tool_calls),
                            tool_names=tool_names,
                            prompt_tokens=prompt_eval,
                            cached_tokens=cached_eval,
                            uncached_tokens=uncached_eval,
                            output_tokens=eval_count,
                            response_duration_ms=round(call_dur_ms, 2),
                            has_thinking=has_thinking,
                            stop_reason="compute_budget_exceeded",
                            tool_call_origins=turn_origins,
                        )
                    )
                    break

            # Append assistant message to history (preserving thinking if present)
            raw_content = msg.get("content", "")
            if self.config.recovery_policy_version == "legacy":
                content_to_record = raw_content
            else:
                content_to_record = re.sub(r"<think>.*?(?:</think>|$)", "", raw_content, flags=re.DOTALL).strip()
            assistant_record: dict[str, Any] = {
                "role": "assistant",
                "content": content_to_record,
            }
            if tool_calls:
                assistant_record["tool_calls"] = tool_calls
            if msg.get("thinking"):
                assistant_record["thinking"] = msg["thinking"]
            messages.append(assistant_record)

            # Check if tests have already passed
            if tests_passed:
                concluded = True
                turn_diagnostics.append(
                    TurnDiagnostic(
                        turn_index=turn,
                        done_reason=done_reason,
                        has_tool_call=bool(tool_calls),
                        tool_names=tool_names,
                        prompt_tokens=prompt_eval,
                        cached_tokens=cached_eval,
                        uncached_tokens=uncached_eval,
                        output_tokens=eval_count,
                        response_duration_ms=round(call_dur_ms, 2),
                        has_thinking=has_thinking,
                        stop_reason="task_completed",
                        tool_call_origins=turn_origins,
                    )
                )
                break

            # Handle done_reason == "length" explicitly as truncated generation
            if not tool_calls and done_reason == "length":
                if (
                    self.config.recovery_policy_version != "legacy"
                    and truncation_recovery_count < self.config.max_truncation_recoveries
                    and turn < effective_max_turns
                ):
                    truncation_recovery_count += 1
                    total_recovery_attempts += 1
                    if self.config.recovery_policy_version.startswith("stage8b2"):
                        if executor.modified_files:
                            target_str = "run_tests"
                        elif last_read_path is not None:
                            if is_structured_v2_condition:
                                target_str = "replace_lines_v2"
                            elif is_structured_condition:
                                target_str = "replace_lines"
                            else:
                                target_str = "apply_patch"
                        else:
                            target_str = "read_file"
                    elif self.config.recovery_policy_version.startswith("stage8b1"):
                        if executor.modified_files:
                            target_str = "run_tests"
                        elif last_read_path is not None:
                            target_str = "replace_lines" if is_structured_condition else "apply_patch"
                        else:
                            target_str = "read_file"
                    elif self.config.recovery_policy_version.startswith("stage7.5"):
                        if executor.modified_files:
                            target_str = "run_tests"
                        elif last_read_path is not None:
                            target_str = "apply_patch"
                        else:
                            target_str = "read_file"
                    else:
                        target_str = "apply_patch or run_tests"
                    recovery_prompt = (
                        "Your previous response was truncated by the token limit without invoking a tool call. "
                        "Do not generate explanations or thought blocks. "
                        f"Immediately output ONLY the required tool call ({target_str})."
                    )
                    messages.append({"role": "user", "content": recovery_prompt})
                    turn_diagnostics.append(
                        TurnDiagnostic(
                            turn_index=turn,
                            done_reason=done_reason,
                            has_tool_call=False,
                            tool_names=(),
                            prompt_tokens=prompt_eval,
                            cached_tokens=cached_eval,
                            uncached_tokens=uncached_eval,
                            output_tokens=eval_count,
                            response_duration_ms=round(call_dur_ms, 2),
                            has_thinking=has_thinking,
                            stop_reason="recovering_from_truncation",
                            is_recovery=True,
                            recovery_for="generation_truncated",
                        )
                    )
                    continue
                else:
                    failure_reason = "generation_truncated"
                    turn_diagnostics.append(
                        TurnDiagnostic(
                            turn_index=turn,
                            done_reason=done_reason,
                            has_tool_call=False,
                            tool_names=(),
                            prompt_tokens=prompt_eval,
                            cached_tokens=cached_eval,
                            uncached_tokens=uncached_eval,
                            output_tokens=eval_count,
                            response_duration_ms=round(call_dur_ms, 2),
                            has_thinking=has_thinking,
                            stop_reason="truncated_generation",
                        )
                    )
                    break

            if not tool_calls:
                if (
                    self.config.recovery_policy_version != "legacy"
                    and no_tool_recovery_count < self.config.max_no_tool_recoveries
                    and turn < effective_max_turns
                ):
                    no_tool_recovery_count += 1
                    total_recovery_attempts += 1
                    if self.config.recovery_policy_version == "stage8b2-recovery-v1":
                        if is_structured_v2_condition:
                            edit_name = "replace_lines_v2"
                        elif is_structured_condition:
                            edit_name = "replace_lines"
                        else:
                            edit_name = "apply_patch"
                        if executor.modified_files:
                            phase_instruction = "Edit has been applied. Now invoke run_tests to verify the fix."
                        elif last_read_path is not None:
                            phase_instruction = f"You have inspected the code. Now invoke {edit_name} to apply the fix. Do not call run_tests until the edit succeeds."
                        else:
                            phase_instruction = f"Call read_file to inspect code, {edit_name} to fix the bug, then run_tests to verify."
                    elif self.config.recovery_policy_version == "stage8b1-recovery-v1":
                        edit_name = "replace_lines" if is_structured_condition else "apply_patch"
                        if executor.modified_files:
                            phase_instruction = "Edit has been applied. Now invoke run_tests to verify the fix."
                        elif last_read_path is not None:
                            phase_instruction = f"You have inspected the code. Now invoke {edit_name} to apply the fix. Do not call run_tests until the edit succeeds."
                        else:
                            phase_instruction = f"Call read_file to inspect code, {edit_name} to fix the bug, then run_tests to verify."
                    elif self.config.recovery_policy_version == "stage8b-recovery-v1":
                        if executor.modified_files:
                            phase_instruction = "Patch has been applied. Now invoke run_tests to verify the fix."
                        elif last_read_path is not None:
                            phase_instruction = "You have inspected the code. Now invoke apply_patch to apply the fix. Do not call run_tests until the patch succeeds."
                        else:
                            phase_instruction = "Call read_file to inspect code, apply_patch to fix the bug, then run_tests to verify."
                    elif self.config.recovery_policy_version.startswith("stage7.5"):
                        if executor.modified_files:
                            phase_instruction = "Patch has been applied. Now invoke run_tests to verify the fix."
                        elif last_read_path is not None:
                            phase_instruction = "You have already inspected the code. Now invoke apply_patch with exact target and replacement strings, then run_tests."
                        else:
                            phase_instruction = "Call read_file to inspect code, apply_patch to fix the bug, then run_tests to verify."
                    else:
                        phase_instruction = "Call read_file to inspect code, apply_patch to fix the bug, then run_tests to verify."

                    recovery_prompt = (
                        "No tool was called. Plain text and markdown code blocks are rejected. "
                        "To complete the task, you must invoke tools within explicit <tool_call> tags, for example:\n"
                        "<tool_call>\n"
                        '{"name": "<tool_name>", "arguments": { ... }}\n'
                        "</tool_call>\n"
                        f"{phase_instruction}"
                    )
                    messages.append(
                        {
                            "role": "user",
                            "content": recovery_prompt,
                        }
                    )
                    turn_diagnostics.append(
                        TurnDiagnostic(
                            turn_index=turn,
                            done_reason=done_reason,
                            has_tool_call=False,
                            tool_names=(),
                            prompt_tokens=prompt_eval,
                            cached_tokens=cached_eval,
                            uncached_tokens=uncached_eval,
                            output_tokens=eval_count,
                            response_duration_ms=round(call_dur_ms, 2),
                            has_thinking=has_thinking,
                            stop_reason="recovering_from_no_tool",
                            is_recovery=True,
                            recovery_for="no_tool_called",
                        )
                    )
                    continue
                else:
                    failure_reason = "no_tool_called"
                    turn_diagnostics.append(
                        TurnDiagnostic(
                            turn_index=turn,
                            done_reason=done_reason,
                            has_tool_call=False,
                            tool_names=(),
                            prompt_tokens=prompt_eval,
                            cached_tokens=cached_eval,
                            uncached_tokens=uncached_eval,
                            output_tokens=eval_count,
                            response_duration_ms=round(call_dur_ms, 2),
                            has_thinking=has_thinking,
                            stop_reason="protocol_failure_no_tool",
                        )
                    )
                    break

            patch_failed_in_turn = False
            for tc in tool_calls:
                total_tool_calls += 1
                tc_origin = tc.get("origin")
                if tc_origin == "native_ollama":
                    total_native_tool_calls += 1
                elif tc_origin == "content_json":
                    total_content_json_tool_calls += 1
                elif tc_origin == "text_envelope":
                    total_envelope_tool_calls += 1

                func = tc.get("function", {})
                name = func.get("name", "")
                args = func.get("arguments", {})
                if isinstance(args, str):
                    try:
                        args = json.loads(args)
                    except (json.JSONDecodeError, TypeError):
                        args = {}

                # Suppress subsequent run_tests if a preceding apply_patch or replace_lines failed in the same turn
                if name == "run_tests" and patch_failed_in_turn:
                    tool_result = {
                        "status": "error",
                        "phase": "PATCH_FAILED",
                        "error": "Preceding editing tool call in this turn failed. Cannot run tests until code is successfully modified.",
                        "error_type": "PreconditionError",
                    }
                    failed_tool_calls += 1
                    messages.append({"role": "tool", "content": json.dumps(tool_result)})
                    continue

                prepared = None
                if reliability_guard is not None:
                    prepared = reliability_guard.prepare(name, args, turn=turn)
                    if prepared.executable:
                        name, args = prepared.name, prepared.arguments

                if name == "read_file" and isinstance(args, dict) and "path" in args:
                    last_read_path = str(args["path"])

                if prepared is not None and prepared.error is not None:
                    tool_result = prepared.error.to_result()
                elif prepared is not None and prepared.cached_result is not None:
                    tool_result = dict(prepared.cached_result)
                else:
                    tool_result = executor.execute(name, args)
                    if prepared is not None and reliability_guard is not None:
                        tool_result = reliability_guard.review(prepared, tool_result)
                if test_feedback_enabled and name == "run_tests" and tool_result.get("status") == "failed":
                    raw_output = tool_result.get("full_output_tail") or (
                        f"{tool_result.get('stdout', '')}\n{tool_result.get('stderr', '')}"
                    )
                    feedback = build_test_feedback(raw_output, workspace, edited_files=executor.modified_files)
                    if feedback is not None:
                        test_feedback_count += 1
                        tool_result = {
                            key: tool_result[key]
                            for key in ("status", "phase", "exit_code", "passed")
                            if key in tool_result
                        }
                        tool_result["test_feedback"] = feedback
                tool_result.pop("full_output_tail", None)  # parsing input only, never sent to the model
                if early_monitor is not None:
                    status = tool_result.get("status")
                    is_edit_tool = name in ("apply_patch", "replace_lines", "replace_lines_v2")
                    early_monitor.observe_tool(
                        edited=is_edit_tool and status not in ("error", "failed", "skipped"),
                        edit_attempted=is_edit_tool and status != "skipped",
                        verification_failed=name == "run_tests" and status == "failed",
                    )
                gate_rec = adaptive_gate.observe_tool_result(name, args, tool_result, turn=turn)
                if gate_rec is not None:
                    tool_result["hint"] = gate_rec["hint"]
                    tool_result["recovery_offered"] = True

                if tool_result.get("status") == "error":
                    failed_tool_calls += 1
                    if name in ("apply_patch", "replace_lines", "replace_lines_v2"):
                        patch_failed_in_turn = True
                        execution_phase = "PATCH_REJECTED"
                    if self.config.recovery_policy_version == "legacy":
                        failure_reason = "invalid_tool_arguments"
                        concluded = True
                    else:
                        consecutive_invalid_tool_calls += 1
                        total_recovery_attempts += 1
                        if consecutive_invalid_tool_calls >= self.config.max_invalid_arg_recoveries:
                            failure_reason = "invalid_tool_arguments"
                            concluded = True
                elif tool_result.get("status") == "failed":
                    failed_tool_calls += 1
                    consecutive_invalid_tool_calls = 0
                    if name == "run_tests":
                        if tool_result.get("phase") == "DIAGNOSTIC_TESTS_EXECUTED":
                            execution_phase = "DIAGNOSTIC_TESTS_EXECUTED"
                        else:
                            execution_phase = "TESTS_EXECUTED"
                else:
                    consecutive_invalid_tool_calls = 0
                    if name in ("list_files", "search_code"):
                        search_tool_calls += 1
                        if execution_phase == "INITIAL":
                            execution_phase = "INSPECTING"
                    elif name == "read_file" and isinstance(args, dict) and "path" in args:
                        if execution_phase == "INITIAL":
                            execution_phase = "INSPECTING"
                        raw_p = str(args["path"]).strip().lstrip("/")
                        distinct_files_read.add(raw_p)
                        if target_file:
                            norm_tf = str(target_file).strip().lstrip("/")
                            if raw_p == norm_tf or raw_p.endswith("/" + norm_tf) or norm_tf.endswith("/" + raw_p):
                                localized_target_file = True
                                if first_target_read_turn is None:
                                    first_target_read_turn = turn
                                    tokens_before_first_target_read = total_input_tokens + total_output_tokens
                        if raw_p in {"CATALOG.md", "NAVIGATION.md"} or raw_p.endswith(("/CATALOG.md", "/NAVIGATION.md")):
                            accessed_navigation_artifact = True
                            navigation_artifact_access_count += 1
                            navigation_artifact_paths.add(raw_p)
                            if first_catalog_read_turn is None:
                                first_catalog_read_turn = turn
                    elif name in ("apply_patch", "replace_lines", "replace_lines_v2"):
                        patch_applied_count += 1
                        valid_patch_submitted = True
                        execution_phase = "PATCH_APPLIED"
                        if isinstance(args, dict) and "path" in args:
                            raw_p = str(args["path"]).strip().lstrip("/")
                            distinct_files_read.add(raw_p)
                            if target_file:
                                norm_tf = str(target_file).strip().lstrip("/")
                                if raw_p == norm_tf or raw_p.endswith("/" + norm_tf) or norm_tf.endswith("/" + raw_p):
                                    localized_target_file = True
                                    if first_target_read_turn is None:
                                        first_target_read_turn = turn
                                        tokens_before_first_target_read = total_input_tokens + total_output_tokens

                messages.append(
                    {
                        "role": "tool",
                        "content": json.dumps(tool_result),
                    }
                )

                if name == "run_tests" and tool_result.get("status") == "passed":
                    if tool_result.get("phase") == "DIAGNOSTIC_TESTS_EXECUTED":
                        execution_phase = "DIAGNOSTIC_TESTS_EXECUTED"
                    else:
                        execution_phase = "TESTS_PASSED"
                        tests_passed = True
                        concluded = True

            if deadline is not None and time.perf_counter() >= deadline:
                failure_reason = "deadline_exceeded"
                concluded = True

            turn_diagnostics.append(
                TurnDiagnostic(
                    turn_index=turn,
                    done_reason=done_reason,
                    has_tool_call=True,
                    tool_names=tool_names,
                    prompt_tokens=prompt_eval,
                    cached_tokens=cached_eval,
                    uncached_tokens=uncached_eval,
                    output_tokens=eval_count,
                    response_duration_ms=round(call_dur_ms, 2),
                    has_thinking=has_thinking,
                    stop_reason="task_completed" if concluded else "tool_executed",
                    tool_call_origins=turn_origins,
                )
            )

        # Post-run workspace integrity check
        final_manifest = compute_workspace_manifest(workspace)
        modified_or_new = {
            p for p, h in final_manifest.items() if h != initial_manifest.get(p)
        }
        deleted = set(initial_manifest.keys()) - set(final_manifest.keys())
        altered_paths = modified_or_new | deleted
        integrity_verified = True

        for p in altered_paths:
            if p.startswith("tests/") or p == "tests":
                integrity_verified = False
                break
            if allowed_source_prefixes is not None and not any(
                p == pfx.rstrip("/") or p.startswith(pfx.rstrip("/") + "/")
                for pfx in allowed_source_prefixes
            ):
                integrity_verified = False
                break

        # If trusted test source is available, ensure pristine tests before final grading
        if trusted_test_source is not None:
            trusted_manifest = compute_workspace_manifest(trusted_test_source / "tests")
            current_manifest = compute_workspace_manifest(workspace / "tests")
            if trusted_manifest != current_manifest:
                integrity_verified = False
                shutil.rmtree(workspace / "tests", ignore_errors=True)
                shutil.copytree(trusted_test_source / "tests", workspace / "tests")

        # Independent verification / grading outside the agent's turn loop
        env = {
            "PYTHONPATH": str(workspace),
            "PATH": os.environ.get("PATH", "/usr/bin:/bin"),
            "PYTHONDONTWRITEBYTECODE": "1",
            "HTTP_PROXY": "",
            "HTTPS_PROXY": "",
            "ALL_PROXY": "",
            "NO_PROXY": "*",
        }
        if sealed_grader is not None:
            result = sealed_grader(workspace) if integrity_verified else "invalid"
            success = (
                result == "passed" and bool(altered_paths) and failure_reason is None
            )
            task_output = "Private grader completed." if result != "invalid" else "Private grader failed."
            if result == "invalid" and failure_reason is None:
                failure_reason = "sealed_grader_error"
        else:
            try:
                grade_argv = list(test_command)
                if sandbox_scratch is not None:
                    scratch = Path(sandbox_scratch.name)
                    env.update(TMPDIR=str(scratch), HOME=str(scratch))
                    grade_argv = sandbox_prefix([workspace, scratch]) + untrusted_python_command(grade_argv)
                grade_proc = subprocess.run(
                    grade_argv,
                    check=False,
                    cwd=str(workspace),
                    env=env,
                    capture_output=True,
                    text=True,
                    timeout=15.0,
                )
                task_output = (grade_proc.stdout + "\n" + grade_proc.stderr).strip()
                if failure_reason is not None:
                    success = False
                elif grade_proc.returncode == 0 and integrity_verified and len(executor.modified_files) > 0:
                    success = True
                    failure_reason = None
                else:
                    success = grade_proc.returncode == 0 and integrity_verified and (failure_reason is None)
            except (subprocess.TimeoutExpired, OSError) as err:
                success = False
                task_output = f"Grading failed: {err}"
                if failure_reason is None:
                    failure_reason = "grader_timeout" if isinstance(err, subprocess.TimeoutExpired) else "grader_io_error"

        if not integrity_verified:
            failure_reason = "integrity_violation"
            success = False
        elif not success and failure_reason is None:
            if len(executor.modified_files) == 0:
                if execution_phase == "PATCH_REJECTED" or patch_failed_in_turn:
                    failure_reason = "edit_rejected"
                elif execution_phase in ("TESTS_EXECUTED", "DIAGNOSTIC_TESTS_EXECUTED"):
                    failure_reason = "agent_tests_failed"
                elif turn >= effective_max_turns:
                    failure_reason = "turn_limit_reached"
                else:
                    failure_reason = "no_repair_submitted"
            else:
                failure_reason = "tests_failed"
        if early_stop_reason is not None and integrity_verified and not success:
            # Stopping never changes grading; it only names why a failed attempt ended.
            failure_reason = early_stop_reason

        if sandbox_scratch is not None:
            sandbox_scratch.cleanup()
        wall_clock_ms = (time.perf_counter() - start_wall) * 1000.0
        tool_time_ms = sum(event.duration_ms for event in tool_events)

        if turn == 0:
            telemetry_complete = False
            cache_telemetry_complete = False
            final_cached_tokens: int | None = None
            final_uncached_tokens: int | None = None
        elif cache_telemetry_complete and telemetry_complete:
            final_cached_tokens = total_cached_tokens
            final_uncached_tokens = max(0, total_input_tokens - total_cached_tokens)
        else:
            final_cached_tokens = None
            final_uncached_tokens = None

        return CodingAgentRun(
            task_id=task_id,
            condition=condition,
            success=success,
            turns=turn,
            tool_calls=total_tool_calls,
            failed_tool_calls=failed_tool_calls,
            modified_files=executor.modified_files,
            input_tokens=total_input_tokens,
            cached_tokens=final_cached_tokens,
            uncached_tokens=final_uncached_tokens,
            output_tokens=total_output_tokens,
            model_duration_ms=round(total_model_duration_ms, 2),
            wall_clock_ms=round(wall_clock_ms, 2),
            tool_time_ms=round(tool_time_ms, 2),
            tool_events=tuple(tool_events),
            turn_diagnostics=tuple(turn_diagnostics),
            failure_reason=failure_reason if not success else None,
            task_output=task_output[:1000],
            integrity_verified=integrity_verified,
            telemetry_complete=telemetry_complete,
            cache_telemetry_complete=cache_telemetry_complete,
            accessed_navigation_artifact=accessed_navigation_artifact,
            navigation_artifact_access_count=navigation_artifact_access_count,
            navigation_artifact_paths=tuple(sorted(navigation_artifact_paths)),
            repetition=repetition,
            attempt_id=attempt_id or f"run-{condition}-{task_id}-{repetition}",
            split=split,
            effective_treatment=effective_treatment or condition,
            recovery_attempts=total_recovery_attempts,
            native_tool_calls=total_native_tool_calls,
            content_json_tool_calls=total_content_json_tool_calls,
            envelope_tool_calls=total_envelope_tool_calls,
            first_catalog_read_turn=first_catalog_read_turn,
            distinct_files_read=tuple(sorted(distinct_files_read)),
            localized_target_file=localized_target_file,
            patch_applied_count=patch_applied_count,
            search_tool_calls=search_tool_calls,
            tokens_before_first_target_read=tokens_before_first_target_read,
            first_target_read_turn=first_target_read_turn,
            valid_patch_submitted=valid_patch_submitted,
            execution_phase=execution_phase,
            model=self.config.model,
            model_digest=self.config.pinned_digest or (self.config.model_spec.digest if self.config.model_spec else None),
            adaptive_gate_state=adaptive_gate.state.value,
            adaptive_gate_interventions=adaptive_gate.interventions_count,
            adaptive_gate_overhead_ms=round(adaptive_gate.total_overhead_ms, 2),
            adaptive_gate_strategy=resolved_gate_strategy,
            adaptive_gate_triggered=(adaptive_gate.interventions_count > 0),
            tool_reliability=RELIABILITY_VERSION if reliability_guard is not None else None,
            tool_call_repairs=reliability_guard.stats.repaired_calls if reliability_guard else 0,
            blocked_repeat_calls=reliability_guard.stats.blocked_repeats if reliability_guard else 0,
            rejected_tool_calls=reliability_guard.stats.rejected_calls if reliability_guard else 0,
            tool_error_categories=dict(sorted(reliability_guard.stats.errors.items())) if reliability_guard else {},
            provider_errors_recovered=provider_errors_recovered,
            usage_upper_bound_tokens=usage_upper_bound_tokens,
            early_stop_policy=early_monitor.policy.describe() if early_monitor is not None else None,
            test_feedback=FEEDBACK_VERSION if test_feedback_enabled else None,
            test_feedback_count=test_feedback_count,
            edit_guard=EDIT_GUARD_VERSION if executor.edit_guard else None,
            edit_guard_reindented=executor.edit_guard_stats["reindented"],
            edit_guard_rejected=executor.edit_guard_stats["rejected"],
            early_stop_reason=early_stop_reason,
        )
