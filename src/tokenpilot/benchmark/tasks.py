"""Real coding benchmark tasks and provenance documentation."""
from __future__ import annotations

from collections.abc import Sequence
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
    historical_split: str | None = None
    prospective_split: str | None = None
    target_path_disclosed: bool = False
    prior_evaluation_exposure: tuple[str, ...] = ()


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
    historical_split="training",
    prospective_split="training",
    target_path_disclosed=True,
    prior_evaluation_exposure=(
        "stage7_pilot_run",
        "stage7_cost_benchmark_run",
        "stage7_5_verified_repair_run",
        "stage7_6_reliability_ablation_run",
    ),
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
    historical_split="validation",
    prospective_split="validation",
    target_path_disclosed=False,
    prior_evaluation_exposure=(),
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
    historical_split="holdout",
    prospective_split="training",
    target_path_disclosed=False,
    prior_evaluation_exposure=("stage7_pilot_run", "stage7_active_static_pilot_run"),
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
    historical_split="training",
    prospective_split="training",
    target_path_disclosed=True,
    prior_evaluation_exposure=(),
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
    historical_split="validation",
    prospective_split="validation",
    target_path_disclosed=False,
    prior_evaluation_exposure=(),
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
    historical_split="holdout",
    prospective_split="holdout",
    target_path_disclosed=False,
    prior_evaluation_exposure=(),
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


TASK_INT2BYTES_PROSPECTIVE = CodingTask(
    task_id="rsa-int2bytes-fill-size",
    title="Reject negative fill_size in int2bytes",
    description=TASK_INT2BYTES.description,
    target_file=TASK_INT2BYTES.target_file,
    test_command=TASK_INT2BYTES.test_command,
    failing_test_name=TASK_INT2BYTES.failing_test_name,
    initial_failure_reason=TASK_INT2BYTES.initial_failure_reason,
    reference_fix_description=TASK_INT2BYTES.reference_fix_description,
    provenance=TASK_INT2BYTES.provenance,
    split="training",
    repo_name=TASK_INT2BYTES.repo_name,
    repo_upstream=TASK_INT2BYTES.repo_upstream,
    repo_commit=TASK_INT2BYTES.repo_commit,
    repo_license=TASK_INT2BYTES.repo_license,
    repo_source=TASK_INT2BYTES.repo_source,
    allowed_source_prefixes=TASK_INT2BYTES.allowed_source_prefixes,
    task_type="navigation_sensitive",
    defect_origin=TASK_INT2BYTES.defect_origin,
    historical_split="holdout",
    prospective_split="training",
    target_path_disclosed=False,
    prior_evaluation_exposure=("stage7_pilot_run", "stage7_active_static_pilot_run"),
)

PROSPECTIVE_TRAIN_TASKS: tuple[CodingTask, ...] = (
    TASK_ASSERT_INT,
    TASK_TINYDB_OPERATIONS_INCREMENT,
    TASK_INT2BYTES_PROSPECTIVE,
)
PROSPECTIVE_VALIDATION_TASKS: tuple[CodingTask, ...] = (
    TASK_BYTE_SIZE,
    TASK_TINYDB_QUERIES_MATCHES_FLAGS,
)
PROSPECTIVE_HOLDOUT_TASKS: tuple[CodingTask, ...] = (
    TASK_TINYDB_STORAGE_READONLY_WRITE,
)

PROSPECTIVE_BENCHMARK_TASKS: tuple[CodingTask, ...] = (
    TASK_ASSERT_INT,
    TASK_TINYDB_OPERATIONS_INCREMENT,
    TASK_INT2BYTES_PROSPECTIVE,
    TASK_BYTE_SIZE,
    TASK_TINYDB_QUERIES_MATCHES_FLAGS,
    TASK_TINYDB_STORAGE_READONLY_WRITE,
)

TASK_AUDIT_CLASSIFICATIONS: dict[str, dict[str, Any]] = {
    "rsa-assert-int-bool": {
        "historical_split": "training",
        "prospective_split": "training",
        "task_type": "direct_file_control",
        "target_path_disclosed": True,
        "disclosed_path": "rsa/core.py",
        "solution_leakage": False,
        "prior_evaluation_exposure": (
            "stage7_pilot_run",
            "stage7_cost_benchmark_run",
            "stage7_5_verified_repair_run",
            "stage7_6_reliability_ablation_run",
        ),
        "contamination_status": "debugging_smoke_only",
        "audit_rationale": "Task prompt explicitly discloses rsa/core.py; suitable as direct-file control or smoke test, not navigation benchmark.",
    },
    "tinydb-operations-increment-type": {
        "historical_split": "training",
        "prospective_split": "training",
        "task_type": "direct_file_control",
        "target_path_disclosed": True,
        "disclosed_path": "tinydb/operations.py",
        "solution_leakage": False,
        "prior_evaluation_exposure": (),
        "contamination_status": "clean_training_control",
        "audit_rationale": "Task prompt explicitly names tinydb/operations.py; historically misdescribed as navigation-sensitive, prospectively classified as direct_file_control.",
    },
    "rsa-int2bytes-fill-size": {
        "historical_split": "holdout",
        "prospective_split": "training",
        "task_type": "navigation_sensitive",
        "target_path_disclosed": False,
        "disclosed_path": None,
        "solution_leakage": False,
        "prior_evaluation_exposure": ("stage7_pilot_run", "stage7_active_static_pilot_run"),
        "contamination_status": "contaminated_for_holdout_valid_for_training",
        "audit_rationale": "Target path rsa/transform.py withheld; previously exposed in Stage 7.2 pilot, reclassified from holdout to training to protect holdout purity.",
    },
    "rsa-byte-size-negative": {
        "historical_split": "validation",
        "prospective_split": "validation",
        "task_type": "navigation_sensitive",
        "target_path_disclosed": False,
        "disclosed_path": None,
        "solution_leakage": False,
        "prior_evaluation_exposure": (),
        "contamination_status": "clean_validation",
        "audit_rationale": "Target path rsa/common.py withheld; zero prior model exposures; valid for validation strategy selection.",
    },
    "tinydb-queries-matches-flags": {
        "historical_split": "validation",
        "prospective_split": "validation",
        "task_type": "navigation_sensitive",
        "target_path_disclosed": False,
        "disclosed_path": None,
        "solution_leakage": False,
        "prior_evaluation_exposure": (),
        "contamination_status": "clean_validation",
        "audit_rationale": "Target path tinydb/queries.py withheld; zero prior model exposures; valid for validation strategy selection.",
    },
    "tinydb-storage-readonly-write": {
        "historical_split": "holdout",
        "prospective_split": "holdout",
        "task_type": "navigation_sensitive",
        "target_path_disclosed": False,
        "disclosed_path": None,
        "solution_leakage": False,
        "prior_evaluation_exposure": (),
        "contamination_status": "clean_holdout",
        "audit_rationale": "Target path tinydb/storages.py withheld; zero prior model exposures; sealed for final untouched holdout evaluation.",
    },
}


def get_task_by_id(task_id: str, *, prospective: bool = False) -> CodingTask:
    if prospective and task_id == "rsa-int2bytes-fill-size":
        return TASK_INT2BYTES_PROSPECTIVE
    for task in BENCHMARK_TASKS:
        if task.task_id == task_id:
            return task
    raise KeyError(f"Unknown benchmark task ID: {task_id}")


class TaskProvenanceError(ValueError):
    """Raised when a benchmark task target file or symbol provenance check fails."""


TASK_PROVENANCE_SYMBOLS: dict[str, str] = {
    "rsa-assert-int-bool": "def assert_int(",
    "rsa-byte-size-negative": "def byte_size(",
    "rsa-int2bytes-fill-size": "def int2bytes(",
    "tinydb-operations-increment-type": "def increment(",
    "tinydb-queries-matches-flags": "def matches(",
    "tinydb-storage-readonly-write": "class JSONStorage(",
}


def validate_task_target_provenance(task: CodingTask) -> dict[str, Any]:
    """Verify that a task's target file exists, defines the tested symbol, and matches trusted tests.

    Offline harness verification utility; does NOT disclose target metadata to the agent.
    """
    target_path = task.repo_source / task.target_file
    if not target_path.exists() or not target_path.is_file():
        raise TaskProvenanceError(
            f"Task '{task.task_id}' declared target_file '{task.target_file}' does not exist at {target_path}"
        )

    target_content = target_path.read_text(encoding="utf-8", errors="replace")
    expected_symbol = TASK_PROVENANCE_SYMBOLS.get(task.task_id)
    if expected_symbol and expected_symbol not in target_content:
        raise TaskProvenanceError(
            f"Task '{task.task_id}' target_file '{task.target_file}' does not define expected symbol '{expected_symbol}'"
        )

    # Validate test command and test file existence
    if task.test_command and len(task.test_command) >= 4:
        # e.g. ("python3", "-m", "unittest", "tests.test_integers", "-k", "test_assert_int_rejects_bool")
        test_mod = task.test_command[3]
        test_rel = test_mod.replace(".", "/") + ".py"
        test_path = task.repo_source / test_rel
        if not test_path.exists() or not test_path.is_file():
            raise TaskProvenanceError(
                f"Task '{task.task_id}' test file '{test_rel}' does not exist at {test_path}"
            )
        test_content = test_path.read_text(encoding="utf-8", errors="replace")
        if task.failing_test_name and task.failing_test_name not in test_content:
            raise TaskProvenanceError(
                f"Task '{task.task_id}' test file '{test_rel}' does not contain test '{task.failing_test_name}'"
            )

    return {
        "task_id": task.task_id,
        "target_file": task.target_file,
        "symbol_verified": expected_symbol is not None,
        "test_verified": True,
        "provenance_verified": True,
    }


def validate_all_benchmark_tasks_provenance() -> list[dict[str, Any]]:
    """Validate target file and symbol provenance for all registered benchmark tasks."""
    return [validate_task_target_provenance(t) for t in BENCHMARK_TASKS]


PROSPECTIVE_REPOSITORIES: dict[str, dict[str, Any]] = {
    "python-rsa": {
        "name": BENCHMARK_REPO_NAME,
        "upstream_url": BENCHMARK_REPO_UPSTREAM,
        "commit": BENCHMARK_REPO_COMMIT,
        "license": BENCHMARK_REPO_LICENSE,
        "source_dir": RSA_REPO_SOURCE,
        "allowed_source_prefixes": ("rsa",),
        "status": "integrated_local",
    },
    "tinydb": {
        "name": TINYDB_REPO_NAME,
        "upstream_url": TINYDB_REPO_UPSTREAM,
        "commit": TINYDB_REPO_COMMIT,
        "license": TINYDB_REPO_LICENSE,
        "source_dir": TINYDB_REPO_SOURCE,
        "allowed_source_prefixes": ("tinydb",),
        "status": "integrated_local",
    },
    "click": {
        "name": "click",
        "upstream_url": "https://github.com/pallets/click",
        "commit": "08b803cf32ceb2ae6a772c62d5da42757a897d44",
        "license": "BSD-3-Clause",
        "source_dir": None,
        "allowed_source_prefixes": ("src/click", "click"),
        "status": "candidate_verified_accessible",
    },
    "marshmallow": {
        "name": "marshmallow",
        "upstream_url": "https://github.com/marshmallow-code/marshmallow",
        "commit": "5761beab39504f469956d2039757f502280d96d2",
        "license": "MIT",
        "source_dir": None,
        "allowed_source_prefixes": ("src/marshmallow", "marshmallow"),
        "status": "candidate_verified_accessible",
    },
    "requests": {
        "name": "requests",
        "upstream_url": "https://github.com/psf/requests",
        "commit": "6f205ff4220b3294c732454a8a30cb28383a81cf",
        "license": "Apache-2.0",
        "source_dir": None,
        "allowed_source_prefixes": ("src/requests", "requests"),
        "status": "candidate_verified_accessible",
    },
    "urllib3": {
        "name": "urllib3",
        "upstream_url": "https://github.com/urllib3/urllib3",
        "commit": "01cd60b539420b9e8ddf1883b4b5e2d6b38c35d9",
        "license": "MIT",
        "source_dir": None,
        "allowed_source_prefixes": ("src/urllib3", "urllib3"),
        "status": "candidate_verified_accessible",
    },
}

PROSPECTIVE_20_TASK_SPECIFICATIONS: dict[str, dict[str, Any]] = {
    # Category 1: Boundary / Off-by-One (4 tasks)
    "rsa-int2bytes-fill-size": {
        "repo": "python-rsa",
        "upstream": BENCHMARK_REPO_UPSTREAM,
        "commit": BENCHMARK_REPO_COMMIT,
        "license": BENCHMARK_REPO_LICENSE,
        "category": "boundary_off_by_one",
        "split": "development",
        "task_type": "navigation_sensitive",
        "target_file": "rsa/transform.py",
        "provenance": "Upstream historical boundary check / test_raises_ValueError_when_negative_fill_size",
        "grader_status": "integrated_executable",
    },
    "rsa-byte-size-negative": {
        "repo": "python-rsa",
        "upstream": BENCHMARK_REPO_UPSTREAM,
        "commit": BENCHMARK_REPO_COMMIT,
        "license": BENCHMARK_REPO_LICENSE,
        "category": "boundary_off_by_one",
        "split": "validation",
        "task_type": "navigation_sensitive",
        "target_file": "rsa/common.py",
        "provenance": "Upstream historical validation / test_byte_size_rejects_negative",
        "grader_status": "integrated_executable",
    },
    "marshmallow-pluck-empty-datakey": {
        "repo": "marshmallow",
        "upstream": "https://github.com/marshmallow-code/marshmallow",
        "commit": "5761beab39504f469956d2039757f502280d96d2",
        "license": "MIT",
        "category": "boundary_off_by_one",
        "split": "development",
        "task_type": "direct_file_control",
        "target_file": "src/marshmallow/fields.py",
        "provenance": "Commit 5761beab39 (Pluck empty data_key handling)",
        "grader_status": "candidate_preregistered",
    },
    "urllib3-timeout-negative-validation": {
        "repo": "urllib3",
        "upstream": "https://github.com/urllib3/urllib3",
        "commit": "01cd60b539420b9e8ddf1883b4b5e2d6b38c35d9",
        "license": "MIT",
        "category": "boundary_off_by_one",
        "split": "development",
        "task_type": "direct_file_control",
        "target_file": "src/urllib3/util/timeout.py",
        "provenance": "PR #4821 / Commit e9b897bcf9 (Negative timeout float validation)",
        "grader_status": "candidate_preregistered",
    },
    # Category 2: Type Validation (3 tasks)
    "rsa-assert-int-bool": {
        "repo": "python-rsa",
        "upstream": BENCHMARK_REPO_UPSTREAM,
        "commit": BENCHMARK_REPO_COMMIT,
        "license": BENCHMARK_REPO_LICENSE,
        "category": "type_validation",
        "split": "development",
        "task_type": "direct_file_control",
        "target_file": "rsa/core.py",
        "provenance": "Upstream historical bugfix / test_assert_int_rejects_bool",
        "grader_status": "integrated_executable",
    },
    "click-choice-normalization": {
        "repo": "click",
        "upstream": "https://github.com/pallets/click",
        "commit": "08b803cf32ceb2ae6a772c62d5da42757a897d44",
        "license": "BSD-3-Clause",
        "category": "type_validation",
        "split": "validation",
        "task_type": "navigation_sensitive",
        "target_file": "src/click/types.py",
        "provenance": "Issue #1823 / Commit 42618991a0 (Case-insensitive choice normalization)",
        "grader_status": "candidate_preregistered",
    },
    "marshmallow-email-idn": {
        "repo": "marshmallow",
        "upstream": "https://github.com/marshmallow-code/marshmallow",
        "commit": "5761beab39504f469956d2039757f502280d96d2",
        "license": "MIT",
        "category": "type_validation",
        "split": "holdout",
        "task_type": "navigation_sensitive",
        "target_file": "src/marshmallow/validate.py",
        "provenance": "PR #2937 / Commit f07eadc87d (Email validator IDN domain support)",
        "grader_status": "candidate_preregistered",
    },
    # Category 3: State Mutation / Lease Leak (3 tasks)
    "tinydb-queries-matches-flags": {
        "repo": "tinydb",
        "upstream": TINYDB_REPO_UPSTREAM,
        "commit": TINYDB_REPO_COMMIT,
        "license": TINYDB_REPO_LICENSE,
        "category": "state_mutation_lease_leak",
        "split": "validation",
        "task_type": "navigation_sensitive",
        "target_file": "tinydb/queries.py",
        "provenance": "Upstream historical boundary check / test_matches_query_hash_includes_flags",
        "grader_status": "integrated_executable",
    },
    "requests-headers-mutability": {
        "repo": "requests",
        "upstream": "https://github.com/psf/requests",
        "commit": "6f205ff4220b3294c732454a8a30cb28383a81cf",
        "license": "Apache-2.0",
        "category": "state_mutation_lease_leak",
        "split": "validation",
        "task_type": "navigation_sensitive",
        "target_file": "src/requests/models.py",
        "provenance": "PR #7431 / Commit e511bc7277 (Headers dictionary in-place mutation leak)",
        "grader_status": "candidate_preregistered",
    },
    "requests-session-hooks-copy": {
        "repo": "requests",
        "upstream": "https://github.com/psf/requests",
        "commit": "6f205ff4220b3294c732454a8a30cb28383a81cf",
        "license": "Apache-2.0",
        "category": "state_mutation_lease_leak",
        "split": "holdout",
        "task_type": "navigation_sensitive",
        "target_file": "src/requests/sessions.py",
        "provenance": "PR #7425 / Commit b684dcb9bb (Session hooks shallow-copy mutation)",
        "grader_status": "candidate_preregistered",
    },
    # Category 4: Contract / Interface Incompatibility (4 tasks)
    "requests-encode-files-getattr": {
        "repo": "requests",
        "upstream": "https://github.com/psf/requests",
        "commit": "6f205ff4220b3294c732454a8a30cb28383a81cf",
        "license": "Apache-2.0",
        "category": "contract_interface_incompatibility",
        "split": "development",
        "task_type": "navigation_sensitive",
        "target_file": "src/requests/models.py",
        "provenance": "PR #7502 / Commit 6f205ff422 (_encode_files wrapper compatibility)",
        "grader_status": "candidate_preregistered",
    },
    "marshmallow-schema-nested-many": {
        "repo": "marshmallow",
        "upstream": "https://github.com/marshmallow-code/marshmallow",
        "commit": "5761beab39504f469956d2039757f502280d96d2",
        "license": "MIT",
        "category": "contract_interface_incompatibility",
        "split": "holdout",
        "task_type": "navigation_sensitive",
        "target_file": "src/marshmallow/fields.py",
        "provenance": "Issue #1872 / Commit 65c6f6630f (Nested many=True default list handling)",
        "grader_status": "candidate_preregistered",
    },
    "urllib3-headerdict-eq-dict": {
        "repo": "urllib3",
        "upstream": "https://github.com/urllib3/urllib3",
        "commit": "01cd60b539420b9e8ddf1883b4b5e2d6b38c35d9",
        "license": "MIT",
        "category": "contract_interface_incompatibility",
        "split": "validation",
        "task_type": "navigation_sensitive",
        "target_file": "src/urllib3/_collections.py",
        "provenance": "PR #4512 / Commit c27d49b29e (HTTPHeaderDict equality with dict)",
        "grader_status": "candidate_preregistered",
    },
    "urllib3-redirect-cross-origin-host": {
        "repo": "urllib3",
        "upstream": "https://github.com/urllib3/urllib3",
        "commit": "01cd60b539420b9e8ddf1883b4b5e2d6b38c35d9",
        "license": "MIT",
        "category": "contract_interface_incompatibility",
        "split": "holdout",
        "task_type": "recovery_infeasible_control",
        "target_file": "src/urllib3/poolmanager.py",
        "provenance": "PR #5126 / Commit 01cd60b539 (Host header stripping on cross-origin redirects)",
        "grader_status": "candidate_preregistered",
    },
    # Category 5: Configuration / Parsing Edge Cases (3 tasks)
    "click-show-envvar-sequence": {
        "repo": "click",
        "upstream": "https://github.com/pallets/click",
        "commit": "08b803cf32ceb2ae6a772c62d5da42757a897d44",
        "license": "BSD-3-Clause",
        "category": "configuration_parsing_edge_cases",
        "split": "development",
        "task_type": "direct_file_control",
        "target_file": "src/click/core.py",
        "provenance": "PR #3884 / Commit 8c73ff1344 (show_envvar formatting for sequence/empty)",
        "grader_status": "candidate_preregistered",
    },
    "marshmallow-url-fragment-empty-path": {
        "repo": "marshmallow",
        "upstream": "https://github.com/marshmallow-code/marshmallow",
        "commit": "5761beab39504f469956d2039757f502280d96d2",
        "license": "MIT",
        "category": "configuration_parsing_edge_cases",
        "split": "validation",
        "task_type": "navigation_sensitive",
        "target_file": "src/marshmallow/validate.py",
        "provenance": "PR #3016 / Commit 902f99c415 (URL fragment validation with empty path)",
        "grader_status": "candidate_preregistered",
    },
    "requests-urldefragauth-ipv6": {
        "repo": "requests",
        "upstream": "https://github.com/psf/requests",
        "commit": "6f205ff4220b3294c732454a8a30cb28383a81cf",
        "license": "Apache-2.0",
        "category": "configuration_parsing_edge_cases",
        "split": "holdout",
        "task_type": "navigation_sensitive",
        "target_file": "src/requests/utils.py",
        "provenance": "PR #6346 / Commit 86b6a4a159 (urldefragauth handling of IPv6 bracketed hosts)",
        "grader_status": "candidate_preregistered",
    },
    # Category 6: Resource Teardown / Cleanup (3 tasks)
    "click-short-help-abbreviation": {
        "repo": "click",
        "upstream": "https://github.com/pallets/click",
        "commit": "08b803cf32ceb2ae6a772c62d5da42757a897d44",
        "license": "BSD-3-Clause",
        "category": "resource_teardown_cleanup",
        "split": "holdout",
        "task_type": "navigation_sensitive",
        "target_file": "src/click/core.py",
        "provenance": "PR #3865 / Commit 70689853e3 (Short help abbreviation sentence extraction)",
        "grader_status": "candidate_preregistered",
    },
    "click-command-interrupt-race": {
        "repo": "click",
        "upstream": "https://github.com/pallets/click",
        "commit": "08b803cf32ceb2ae6a772c62d5da42757a897d44",
        "license": "BSD-3-Clause",
        "category": "resource_teardown_cleanup",
        "split": "holdout",
        "task_type": "recovery_infeasible_control",
        "target_file": "src/click/core.py",
        "provenance": "PR #3818 / Commit 00f257bb8e (KeyboardInterrupt stream resource race condition)",
        "grader_status": "candidate_preregistered",
    },
    "urllib3-gzip-multimember-bounded": {
        "repo": "urllib3",
        "upstream": "https://github.com/urllib3/urllib3",
        "commit": "01cd60b539420b9e8ddf1883b4b5e2d6b38c35d9",
        "license": "MIT",
        "category": "resource_teardown_cleanup",
        "split": "holdout",
        "task_type": "navigation_sensitive",
        "target_file": "src/urllib3/response.py",
        "provenance": "PR #5315 / Commit fdbc9b7007 (GzipDecoder bounded multi-member decompression)",
        "grader_status": "candidate_preregistered",
    },
}


def validate_split_isolation(tasks: Sequence[CodingTask]) -> list[str]:
    """Verify that benchmark task splits are mutually exclusive and holdout tasks are uncontaminated."""
    violations: list[str] = []
    seen_ids: set[str] = set()
    valid_splits = {"training", "development", "validation", "holdout"}

    for t in tasks:
        if t.task_id in seen_ids:
            violations.append(f"Duplicate task ID '{t.task_id}' across splits")
        seen_ids.add(t.task_id)

        if t.split not in valid_splits:
            violations.append(f"Task '{t.task_id}' has unrecognized split '{t.split}'")

        if t.split == "holdout":
            exposures = getattr(t, "prior_evaluation_exposure", ())
            if exposures:
                violations.append(
                    f"Holdout task '{t.task_id}' is contaminated by prior evaluation exposures: {exposures}"
                )

    return violations


