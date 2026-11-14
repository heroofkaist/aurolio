"""Real coding benchmark tasks and provenance documentation."""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

BENCHMARK_REPO_NAME = "python-rsa"
BENCHMARK_REPO_UPSTREAM = "https://github.com/sybrenstuvel/python-rsa"
BENCHMARK_REPO_COMMIT = "42b0e14ffbeeb9d99d1037e6440a2cc61780e4ea"
BENCHMARK_REPO_LICENSE = "Apache-2.0"

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent.parent
DEFAULT_REPO_SOURCE = PROJECT_ROOT / "benchmarks" / "repos" / "python_rsa"


@dataclass(frozen=True)
class CodingTask:
    task_id: str
    title: str
    description: str
    target_file: str
    test_command: tuple[str, ...]
    failing_test_name: str
    initial_failure_reason: str = ""
    reference_fix_description: str = ""
    provenance: str = ""


TASK_ASSERT_INT = CodingTask(
    task_id="rsa-assert-int-bool",
    title="Reject boolean types in assert_int",
    description=(
        "In rsa/core.py, the assert_int function validates that arguments are integers. "
        "However, in Python, bool is a subclass of int, causing assert_int(True, 'param') and "
        "assert_int(False, 'param') to incorrectly pass validation without error. "
        "Fix assert_int in rsa/core.py so that boolean values are rejected by raising a "
        "TypeError specifying that boolean values are not valid integers."
    ),
    target_file="rsa/core.py",
    test_command=("python3", "-m", "unittest", "tests/test_integers.py", "-k", "test_assert_int_rejects_bool"),
    failing_test_name="test_assert_int_rejects_bool",
    initial_failure_reason=(
        "assert_int(True, 'var') incorrectly passes because bool is a subclass of int in Python; "
        "tests/test_integers.py expects TypeError but None is raised."
    ),
    reference_fix_description=(
        "In rsa/core.py, check `if isinstance(var, bool): raise TypeError(...)` before checking `isinstance(var, int)`."
    ),
    provenance="python-rsa upstream bugfix / tests/test_integers.py:test_assert_int_rejects_bool",
)

TASK_BYTE_SIZE = CodingTask(
    task_id="rsa-byte-size-negative",
    title="Reject negative integers in byte_size",
    description=(
        "In rsa/common.py, byte_size(number) calculates the number of bytes required to hold an "
        "unsigned integer. When passed a negative number, byte_size currently calculates an "
        "invalid size rather than rejecting the argument. "
        "Fix byte_size in rsa/common.py to validate that number >= 0 and raise a ValueError "
        "with an informative error message if a negative integer is passed."
    ),
    target_file="rsa/common.py",
    test_command=("python3", "-m", "unittest", "tests/test_common.py", "-k", "test_byte_size_rejects_negative"),
    failing_test_name="test_byte_size_rejects_negative",
    initial_failure_reason=(
        "byte_size(-1) does not validate sign and calculates an erroneous byte count; "
        "tests/test_common.py expects ValueError."
    ),
    reference_fix_description=(
        "In rsa/common.py, add `if number < 0: raise ValueError('Negative numbers cannot be used with byte_size')`."
    ),
    provenance="python-rsa upstream validation check / tests/test_common.py:test_byte_size_rejects_negative",
)

TASK_INT2BYTES = CodingTask(
    task_id="rsa-int2bytes-fill-size",
    title="Reject negative fill_size in int2bytes",
    description=(
        "In rsa/transform.py, int2bytes(number, fill_size) converts an unsigned integer to "
        "big-endian bytes with optional padding to fill_size. If a negative fill_size is passed "
        "(e.g. fill_size=-1), the function silently ignores the invalid argument instead of validating it. "
        "Fix int2bytes in rsa/transform.py to validate that fill_size >= 0 and raise a ValueError "
        "if a negative fill_size is provided."
    ),
    target_file="rsa/transform.py",
    test_command=("python3", "-m", "unittest", "tests/test_transform.py", "-k", "test_raises_ValueError_when_negative_fill_size"),
    failing_test_name="test_raises_ValueError_when_negative_fill_size",
    initial_failure_reason=(
        "int2bytes(1, fill_size=-1) silently ignores negative fill_size; "
        "tests/test_transform.py expects ValueError."
    ),
    reference_fix_description=(
        "In rsa/transform.py, add `if fill_size is not None and fill_size < 0: raise ValueError(...)`."
    ),
    provenance="python-rsa upstream boundary check / tests/test_transform.py:test_raises_ValueError_when_negative_fill_size",
)

BENCHMARK_TASKS: tuple[CodingTask, ...] = (
    TASK_ASSERT_INT,
    TASK_BYTE_SIZE,
    TASK_INT2BYTES,
)


def get_task_by_id(task_id: str) -> CodingTask:
    for task in BENCHMARK_TASKS:
        if task.task_id == task_id:
            return task
    raise KeyError(f"Unknown benchmark task ID: {task_id}")
