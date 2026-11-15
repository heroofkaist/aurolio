"""Real coding benchmark tasks and provenance documentation."""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

BENCHMARK_REPO_NAME = "python-rsa"
BENCHMARK_REPO_UPSTREAM = "https://github.com/sybrenstuvel/python-rsa"
BENCHMARK_REPO_COMMIT = "42b0e14ffbeeb9d99d1037e6440a2cc61780e4ea"
BENCHMARK_REPO_LICENSE = "Apache-2.0"

TINYDB_REPO_NAME = "tinydb"
TINYDB_REPO_UPSTREAM = "https://github.com/msiemens/tinydb"
TINYDB_REPO_COMMIT = "429b27a513f0ad301632379e55667dd99865fb16"
TINYDB_REPO_LICENSE = "MIT"

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent.parent
RSA_REPO_SOURCE = PROJECT_ROOT / "benchmarks" / "repos" / "python_rsa"
TINYDB_REPO_SOURCE = PROJECT_ROOT / "benchmarks" / "repos" / "tinydb"
DEFAULT_REPO_SOURCE = RSA_REPO_SOURCE

REPOSITORIES: dict[str, dict[str, Any]] = {
    "python-rsa": {
        "name": BENCHMARK_REPO_NAME,
        "upstream_url": BENCHMARK_REPO_UPSTREAM,
        "commit": BENCHMARK_REPO_COMMIT,
        "license": BENCHMARK_REPO_LICENSE,
        "source_dir": RSA_REPO_SOURCE,
        "allowed_source_prefixes": ("rsa",),
        "test_provenance": (
            "Benchmark tasks evaluate bugfixes and boundary conditions in python-rsa; "
            "test commands and assertions are frozen for automated evaluation."
        ),
    },
    "tinydb": {
        "name": TINYDB_REPO_NAME,
        "upstream_url": TINYDB_REPO_UPSTREAM,
        "commit": TINYDB_REPO_COMMIT,
        "license": TINYDB_REPO_LICENSE,
        "source_dir": TINYDB_REPO_SOURCE,
        "allowed_source_prefixes": ("tinydb",),
        "test_provenance": (
            "Benchmark tasks evaluate query caching, operations type safety, and storage permissions in tinydb; "
            "test commands and assertions are frozen for automated evaluation."
        ),
    },
}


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
    split: str = "holdout"
    repo_name: str = "python-rsa"
    repo_upstream: str = BENCHMARK_REPO_UPSTREAM
    repo_commit: str = BENCHMARK_REPO_COMMIT
    repo_license: str = BENCHMARK_REPO_LICENSE
    repo_source: Path = DEFAULT_REPO_SOURCE
    allowed_source_prefixes: tuple[str, ...] = ("rsa",)
    task_type: str = "navigation_sensitive"
    defect_origin: str = "upstream_historical"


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
    test_command=("python3", "-m", "unittest", "tests.test_integers", "-k", "test_assert_int_rejects_bool"),
    failing_test_name="test_assert_int_rejects_bool",
    initial_failure_reason=(
        "assert_int(True, 'var') incorrectly passes because bool is a subclass of int in Python; "
        "tests/test_integers.py expects TypeError but None is raised."
    ),
    reference_fix_description=(
        "In rsa/core.py, check `if isinstance(var, bool): raise TypeError(...)` before checking `isinstance(var, int)`."
    ),
    provenance="python-rsa upstream bugfix / tests/test_integers.py:test_assert_int_rejects_bool",
    split="training",
    repo_name="python-rsa",
    repo_upstream=BENCHMARK_REPO_UPSTREAM,
    repo_commit=BENCHMARK_REPO_COMMIT,
    repo_license=BENCHMARK_REPO_LICENSE,
    repo_source=RSA_REPO_SOURCE,
    allowed_source_prefixes=("rsa",),
    task_type="direct_file_control",
    defect_origin="upstream_historical",
)

TASK_BYTE_SIZE = CodingTask(
    task_id="rsa-byte-size-negative",
    title="Reject negative integers in byte_size",
    description=(
        "The byte_size(number) function calculates the number of bytes required to hold an "
        "unsigned integer. When passed a negative number, byte_size currently calculates an "
        "invalid size rather than rejecting the argument. "
        "Locate where byte_size is implemented in the repository and update it to validate "
        "that number >= 0, raising a ValueError with an informative error message if a "
        "negative integer is passed."
    ),
    target_file="rsa/common.py",
    test_command=("python3", "-m", "unittest", "tests.test_common", "-k", "test_byte_size_rejects_negative"),
    failing_test_name="test_byte_size_rejects_negative",
    initial_failure_reason=(
        "byte_size(-1) does not validate sign and calculates an erroneous byte count; "
        "tests/test_common.py expects ValueError."
    ),
    reference_fix_description=(
        "In rsa/common.py, add `if number < 0: raise ValueError('Negative numbers cannot be used with byte_size')`."
    ),
    provenance="python-rsa upstream validation check / tests/test_common.py:test_byte_size_rejects_negative",
    split="validation",
    repo_name="python-rsa",
    repo_upstream=BENCHMARK_REPO_UPSTREAM,
    repo_commit=BENCHMARK_REPO_COMMIT,
    repo_license=BENCHMARK_REPO_LICENSE,
    repo_source=RSA_REPO_SOURCE,
    allowed_source_prefixes=("rsa",),
    task_type="navigation_sensitive",
    defect_origin="upstream_historical",
)

TASK_INT2BYTES = CodingTask(
    task_id="rsa-int2bytes-fill-size",
    title="Reject negative fill_size in int2bytes",
    description=(
        "The int2bytes(number, fill_size) function converts an unsigned integer to "
        "big-endian bytes with optional padding to fill_size. If a negative fill_size is passed "
        "(e.g. fill_size=-1), the function silently ignores the invalid argument instead of validating it. "
        "Locate where int2bytes is implemented in the repository and update it to validate "
        "that fill_size >= 0, raising a ValueError if a negative fill_size is provided."
    ),
    target_file="rsa/transform.py",
    test_command=("python3", "-m", "unittest", "tests.test_transform", "-k", "test_raises_ValueError_when_negative_fill_size"),
    failing_test_name="test_raises_ValueError_when_negative_fill_size",
    initial_failure_reason=(
        "int2bytes(1, fill_size=-1) silently ignores negative fill_size; "
        "tests/test_transform.py expects ValueError."
    ),
    reference_fix_description=(
        "In rsa/transform.py, add `if fill_size is not None and fill_size < 0: raise ValueError(...)`."
    ),
    provenance="python-rsa upstream boundary check / tests/test_transform.py:test_raises_ValueError_when_negative_fill_size",
    split="holdout",
    repo_name="python-rsa",
    repo_upstream=BENCHMARK_REPO_UPSTREAM,
    repo_commit=BENCHMARK_REPO_COMMIT,
    repo_license=BENCHMARK_REPO_LICENSE,
    repo_source=RSA_REPO_SOURCE,
    allowed_source_prefixes=("rsa",),
    task_type="navigation_sensitive",
    defect_origin="upstream_historical",
)

TASK_TINYDB_OPERATIONS_INCREMENT = CodingTask(
    task_id="tinydb-operations-increment-type",
    title="Validate numeric field type in operations.increment",
    description=(
        "In tinydb/operations.py, the increment(field) function returns a transform that increments doc[field] by 1. "
        "However, if doc[field] is a boolean (e.g. True) or is not an instance of int or float, doc[field] += 1 either "
        "incorrectly converts True to 2 (since bool inherits from int) or fails with an unhandled TypeError. "
        "Update increment in tinydb/operations.py so that if doc[field] is a boolean or not an instance of (int, float), "
        "it raises a TypeError specifying that boolean and non-numeric values cannot be incremented."
    ),
    target_file="tinydb/operations.py",
    test_command=("python3", "-m", "unittest", "tests.test_operations", "-k", "test_increment_rejects_non_numeric"),
    failing_test_name="test_increment_rejects_non_numeric",
    initial_failure_reason=(
        "increment('val')({'val': True}) modifies doc['val'] to 2 without error because bool is a subclass of int in Python; "
        "tests/test_operations.py expects TypeError but no exception is raised."
    ),
    reference_fix_description=(
        "In tinydb/operations.py, inside the transform function returned by increment, add "
        "`if isinstance(doc[field], bool) or not isinstance(doc[field], (int, float)): raise TypeError('Cannot increment non-numeric field')` before adding 1."
    ),
    provenance="tinydb operations type check / tests/test_operations.py:test_increment_rejects_non_numeric",
    split="training",
    repo_name="tinydb",
    repo_upstream=TINYDB_REPO_UPSTREAM,
    repo_commit=TINYDB_REPO_COMMIT,
    repo_license=TINYDB_REPO_LICENSE,
    repo_source=TINYDB_REPO_SOURCE,
    allowed_source_prefixes=("tinydb",),
    task_type="direct_file_control",
    defect_origin="synthetic_injected",
)

TASK_TINYDB_QUERIES_MATCHES_FLAGS = CodingTask(
    task_id="tinydb-queries-matches-flags",
    title="Include regex flags in Query.matches hash tuple",
    description=(
        "In TinyDB, queries constructed with Query().<field>.matches(regex, flags=0) support optional regex compilation flags "
        "(such as re.IGNORECASE). However, Query.matches currently omits the flags argument from the query instance's "
        "internal hash tuple. Because queries are cached and compared using this hash tuple, two queries with the same pattern "
        "and path but different flags (e.g. case-insensitive vs case-sensitive) compare as equal and produce identical hashes, "
        "causing incorrect cache collisions. "
        "Locate where Query.matches is implemented in the codebase and update it so that the query hash structure accounts for "
        "the regex compilation flags, ensuring queries with different flags produce distinct hashes and do not compare as equal."
    ),
    target_file="tinydb/queries.py",
    test_command=("python3", "-m", "unittest", "tests.test_queries", "-k", "test_matches_query_hash_includes_flags"),
    failing_test_name="test_matches_query_hash_includes_flags",
    initial_failure_reason=(
        "Query.matches omits flags from the test generation hash tuple; "
        "tests/test_queries.py expects unequal query instances but q_case == q_exact evaluates to True."
    ),
    reference_fix_description=(
        "In tinydb/queries.py, update Query.matches return statement from "
        "`return self._generate_test(test, ('matches', self._path, regex))` to "
        "`return self._generate_test(test, ('matches', self._path, regex, flags))`."
    ),
    provenance="tinydb query cache hash tuple / tests/test_queries.py:test_matches_query_hash_includes_flags",
    split="validation",
    repo_name="tinydb",
    repo_upstream=TINYDB_REPO_UPSTREAM,
    repo_commit=TINYDB_REPO_COMMIT,
    repo_license=TINYDB_REPO_LICENSE,
    repo_source=TINYDB_REPO_SOURCE,
    allowed_source_prefixes=("tinydb",),
    task_type="navigation_sensitive",
    defect_origin="upstream_historical",
)

TASK_TINYDB_STORAGE_READONLY_WRITE = CodingTask(
    task_id="tinydb-storage-readonly-write",
    title="Reject writes on read-only JSONStorage",
    description=(
        "In the storage subsystem of TinyDB, JSONStorage allows opening a storage file with read-only access modes "
        "(such as access_mode='r' or 'rb'). Currently, calling write(data) on a read-only JSONStorage instance attempts "
        "file serialization and seek operations before failing with an internal I/O exception. "
        "Locate where JSONStorage is defined and update write() to validate whether the storage was opened for writing, "
        "raising a PermissionError if write() is invoked on a read-only storage instance before any file operations are attempted."
    ),
    target_file="tinydb/storages.py",
    test_command=("python3", "-m", "unittest", "tests.test_storages", "-k", "test_json_storage_readonly_rejects_write"),
    failing_test_name="test_json_storage_readonly_rejects_write",
    initial_failure_reason=(
        "JSONStorage.write() on a read-only instance does not validate access_mode upfront and raises IOError; "
        "tests/test_storages.py expects PermissionError."
    ),
    reference_fix_description=(
        "In tinydb/storages.py, inside JSONStorage.write, add upfront check: "
        "`if not any(c in self._mode for c in ('+', 'w', 'a')): raise PermissionError('Cannot write to read-only storage')`."
    ),
    provenance="tinydb storage read-only validation / tests/test_storages.py:test_json_storage_readonly_rejects_write",
    split="holdout",
    repo_name="tinydb",
    repo_upstream=TINYDB_REPO_UPSTREAM,
    repo_commit=TINYDB_REPO_COMMIT,
    repo_license=TINYDB_REPO_LICENSE,
    repo_source=TINYDB_REPO_SOURCE,
    allowed_source_prefixes=("tinydb",),
    task_type="navigation_sensitive",
    defect_origin="synthetic_injected",
)

RSA_TASKS: tuple[CodingTask, ...] = (
    TASK_ASSERT_INT,
    TASK_BYTE_SIZE,
    TASK_INT2BYTES,
)

TINYDB_TASKS: tuple[CodingTask, ...] = (
    TASK_TINYDB_OPERATIONS_INCREMENT,
    TASK_TINYDB_QUERIES_MATCHES_FLAGS,
    TASK_TINYDB_STORAGE_READONLY_WRITE,
)

BENCHMARK_TASKS: tuple[CodingTask, ...] = (
    TASK_ASSERT_INT,
    TASK_TINYDB_OPERATIONS_INCREMENT,
    TASK_BYTE_SIZE,
    TASK_TINYDB_QUERIES_MATCHES_FLAGS,
    TASK_INT2BYTES,
    TASK_TINYDB_STORAGE_READONLY_WRITE,
)

DEFAULT_TRAIN_TASKS: tuple[CodingTask, ...] = (TASK_ASSERT_INT, TASK_TINYDB_OPERATIONS_INCREMENT)
DEFAULT_VALIDATION_TASKS: tuple[CodingTask, ...] = (TASK_BYTE_SIZE, TASK_TINYDB_QUERIES_MATCHES_FLAGS)
DEFAULT_HOLDOUT_TASKS: tuple[CodingTask, ...] = (TASK_INT2BYTES, TASK_TINYDB_STORAGE_READONLY_WRITE)


def get_task_by_id(task_id: str) -> CodingTask:
    for task in BENCHMARK_TASKS:
        if task.task_id == task_id:
            return task
    raise KeyError(f"Unknown benchmark task ID: {task_id}")
