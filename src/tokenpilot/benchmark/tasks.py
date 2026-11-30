"""Real coding benchmark tasks and provenance documentation."""
from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any

from .prospective_checks import GRADERS

if TYPE_CHECKING:
    from .sealed_holdout import SealedGrader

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
TINYDB_MATCHES_EXPOSURE = ("stage10b_development_pilot_run",)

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
    sealed_grader: SealedGrader | None = None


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
        "stage8a_navigation_ablation_run",
        "stage8b_repair_reliability_run",
        "stage8b1_structured_editing_run",
        "stage8b2_small_model_reliability_run",
        "stage9a_stronger_model_baseline_run",
        "stage9a1_stronger_model_baseline_run",
        "stage9b_navigation_cost_pilot_run",
        "stage10a_adaptive_recovery_pilot_run",
        "stage10b_development_pilot_run",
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
    prior_evaluation_exposure=(
        "stage7_pilot_run",
        "stage7_active_static_pilot_run",
        "stage7_cost_benchmark_run",
        "stage7_5_verified_repair_run",
        "stage7_6_reliability_ablation_run",
        "stage8a_navigation_ablation_run",
        "stage8b_repair_reliability_run",
        "stage8b1_structured_editing_run",
        "stage8b2_small_model_reliability_run",
        "stage9a_stronger_model_baseline_run",
        "stage9a1_stronger_model_baseline_run",
        "stage9b_navigation_cost_pilot_run",
        "stage10a_adaptive_recovery_pilot_run",
        "stage10b_development_pilot_run",
    ),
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
    prior_evaluation_exposure=("stage10b_development_pilot_run",),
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
    prior_evaluation_exposure=TINYDB_MATCHES_EXPOSURE,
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
    prior_evaluation_exposure=(
        "stage7_pilot_run",
        "stage7_active_static_pilot_run",
        "stage7_cost_benchmark_run",
        "stage7_5_verified_repair_run",
        "stage7_6_reliability_ablation_run",
        "stage8a_navigation_ablation_run",
        "stage8b_repair_reliability_run",
        "stage8b1_structured_editing_run",
        "stage8b2_small_model_reliability_run",
        "stage9a_stronger_model_baseline_run",
        "stage9a1_stronger_model_baseline_run",
        "stage9b_navigation_cost_pilot_run",
        "stage10a_adaptive_recovery_pilot_run",
        "stage10b_development_pilot_run",
    ),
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
            "stage8a_navigation_ablation_run",
            "stage8b_repair_reliability_run",
            "stage8b1_structured_editing_run",
            "stage8b2_small_model_reliability_run",
            "stage9a_stronger_model_baseline_run",
            "stage9a1_stronger_model_baseline_run",
            "stage9b_navigation_cost_pilot_run",
            "stage10a_adaptive_recovery_pilot_run",
            "stage10b_development_pilot_run",
        ),
        "contamination_status": "debugging_smoke_only",
        "audit_rationale": "Task prompt explicitly discloses rsa/core.py; extensively evaluated across Stages 7–10B; strictly barred from holdout splits and suitable only as direct-file control or smoke test.",
    },
    "tinydb-operations-increment-type": {
        "historical_split": "training",
        "prospective_split": "training",
        "task_type": "direct_file_control",
        "target_path_disclosed": True,
        "disclosed_path": "tinydb/operations.py",
        "solution_leakage": False,
        "prior_evaluation_exposure": ("stage10b_development_pilot_run",),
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
        "prior_evaluation_exposure": (
            "stage7_pilot_run",
            "stage7_active_static_pilot_run",
            "stage7_cost_benchmark_run",
            "stage7_5_verified_repair_run",
            "stage7_6_reliability_ablation_run",
            "stage8a_navigation_ablation_run",
            "stage8b_repair_reliability_run",
            "stage8b1_structured_editing_run",
            "stage8b2_small_model_reliability_run",
            "stage9a_stronger_model_baseline_run",
            "stage9a1_stronger_model_baseline_run",
            "stage9b_navigation_cost_pilot_run",
            "stage10a_adaptive_recovery_pilot_run",
            "stage10b_development_pilot_run",
        ),
        "contamination_status": "contaminated_for_holdout_valid_for_training",
        "audit_rationale": "Target path rsa/transform.py withheld; repeatedly exposed across Stages 7–10B; reclassified strictly to training/development and permanently barred from holdout splits.",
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
        "prior_evaluation_exposure": TINYDB_MATCHES_EXPOSURE,
        "contamination_status": "exposed_validation",
        "audit_rationale": "Evaluated in four Stage 10B development arms; eligible for development and validation only.",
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


MINED_CATALOG_PATH = PROJECT_ROOT / "benchmarks" / "tasks" / "mined_catalog.json"
MINED_SNAPSHOT_ROOT = PROJECT_ROOT / ".tokenpilot" / "task-snapshots"


def get_task_by_id(task_id: str, *, prospective: bool = False) -> CodingTask:
    if prospective and task_id == "rsa-int2bytes-fill-size":
        return TASK_INT2BYTES_PROSPECTIVE
    for task in BENCHMARK_TASKS:
        if task.task_id == task_id:
            return task
    if MINED_CATALOG_PATH.is_file():
        from .mining import mined_coding_tasks

        for task in mined_coding_tasks(MINED_CATALOG_PATH, MINED_SNAPSHOT_ROOT):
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
        "commit": "5761beab3985d654d712f9326e08bfb2e2ec9c4c",
        "license": "MIT",
        "source_dir": None,
        "allowed_source_prefixes": ("src/marshmallow", "marshmallow"),
        "status": "candidate_verified_accessible",
    },
    "requests": {
        "name": "requests",
        "upstream_url": "https://github.com/psf/requests",
        "commit": "6f205ff422bccd5e4c4fc0b64c5f3e7df5181db6",
        "license": "Apache-2.0",
        "source_dir": None,
        "allowed_source_prefixes": ("src/requests", "requests"),
        "status": "candidate_verified_accessible",
    },
    "urllib3": {
        "name": "urllib3",
        "upstream_url": "https://github.com/urllib3/urllib3",
        "commit": "01cd60b539f808a65e9c5aa93db1c48292432176",
        "license": "MIT",
        "source_dir": None,
        "allowed_source_prefixes": ("src/urllib3", "urllib3"),
        "status": "candidate_verified_accessible",
    },
}

PROSPECTIVE_20_TASK_SPECIFICATIONS: dict[str, dict[str, Any]] = {
    # Category 1: Boundary / Off-by-One (4 tasks)
    "rsa-int2bytes-fill-size": {
        "task_id": "rsa-int2bytes-fill-size",
        "repo": "python-rsa",
        "upstream": BENCHMARK_REPO_UPSTREAM,
        "commit": BENCHMARK_REPO_COMMIT,
        "parent_commit": "63772a68c3cd74b8714302f33d1ac13ec1a1fa52",
        "issue_or_pr": "Upstream commit 42b0e14ffb",
        "license": BENCHMARK_REPO_LICENSE,
        "category": "boundary_off_by_one",
        "split": "development",
        "task_type": "navigation_sensitive",
        "target_file": "rsa/transform.py",
        "failing_test_name": "test_raises_ValueError_when_negative_fill_size",
        "test_command": ("python3", "-m", "unittest", "tests.test_transform", "-k", "test_raises_ValueError_when_negative_fill_size"),
        "defect_description": "The int2bytes(number, fill_size) function converts an unsigned integer to big-endian bytes with optional padding to fill_size. If a negative fill_size is passed, the function silently ignores the invalid argument instead of validating it.",
        "reference_fix_description": "In rsa/transform.py, validate that fill_size >= 0 when fill_size is not None, raising ValueError if negative.",
        "provenance": "python-rsa upstream boundary check / tests/test_transform.py:test_raises_ValueError_when_negative_fill_size",
        "grader_status": "integrated_executable",
        "prior_evaluation_exposure": (
            "stage7_pilot_run",
            "stage7_active_static_pilot_run",
            "stage7_cost_benchmark_run",
            "stage7_5_verified_repair_run",
            "stage7_6_reliability_ablation_run",
            "stage8a_navigation_ablation_run",
            "stage8b_repair_reliability_run",
            "stage8b1_structured_editing_run",
            "stage8b2_small_model_reliability_run",
            "stage9a_stronger_model_baseline_run",
            "stage9a1_stronger_model_baseline_run",
            "stage9b_navigation_cost_pilot_run",
            "stage10a_adaptive_recovery_pilot_run",
            "stage10b_development_pilot_run",
        ),
    },
    "rsa-byte-size-negative": {
        "task_id": "rsa-byte-size-negative",
        "repo": "python-rsa",
        "upstream": BENCHMARK_REPO_UPSTREAM,
        "commit": BENCHMARK_REPO_COMMIT,
        "parent_commit": "63772a68c3cd74b8714302f33d1ac13ec1a1fa52",
        "issue_or_pr": "Upstream commit 42b0e14ffb",
        "license": BENCHMARK_REPO_LICENSE,
        "category": "boundary_off_by_one",
        "split": "validation",
        "task_type": "navigation_sensitive",
        "target_file": "rsa/common.py",
        "failing_test_name": "test_byte_size_rejects_negative",
        "test_command": ("python3", "-m", "unittest", "tests.test_common", "-k", "test_byte_size_rejects_negative"),
        "defect_description": "The byte_size(number) function calculates the number of bytes required to hold an unsigned integer. When passed a negative number, byte_size calculates an invalid size rather than rejecting the argument.",
        "reference_fix_description": "In rsa/common.py, add validation that number >= 0, raising ValueError if negative.",
        "provenance": "python-rsa upstream validation check / tests/test_common.py:test_byte_size_rejects_negative",
        "grader_status": "integrated_executable",
        "prior_evaluation_exposure": (),
    },
    "marshmallow-pluck-empty-datakey": {
        "task_id": "marshmallow-pluck-empty-datakey",
        "repo": "marshmallow",
        "upstream": "https://github.com/marshmallow-code/marshmallow",
        "commit": "5761beab3985d654d712f9326e08bfb2e2ec9c4c",
        "parent_commit": "d08471b17880c62b789971ada638707a11d3f8d4",
        "issue_or_pr": "Commit 5761beab39",
        "license": "MIT",
        "category": "boundary_off_by_one",
        "split": "development",
        "task_type": "direct_file_control",
        "target_file": "src/marshmallow/fields.py",
        "failing_test_name": "test_pluck_empty_data_key",
        "test_command": ("python3", "-m", "unittest", "tests.test_fields", "-k", "test_pluck_empty_data_key"),
        "defect_description": "In fields.Pluck, when the target field data_key is configured as an empty string '', the field extraction falls back to the default field name because empty string evaluates as falsy in an or-expression.",
        "reference_fix_description": "In src/marshmallow/fields.py, check only_field.data_key if only_field.data_key is not None else self.field_name.",
        "provenance": "Commit 5761beab3985d654d712f9326e08bfb2e2ec9c4c (Fix Pluck handling of empty data_key)",
        "grader_status": "candidate_preregistered",
        "prior_evaluation_exposure": (),
    },
    "urllib3-headerdict-bytes-keys": {
        "task_id": "urllib3-headerdict-bytes-keys",
        "repo": "urllib3",
        "upstream": "https://github.com/urllib3/urllib3",
        "commit": "b8f512b225c99c552f461c5a8ed250652c41ee93",
        "parent_commit": "ca3bfe3774e05ec0b6a88efc1ee650bb67cf19f0",
        "issue_or_pr": "PR #3653",
        "license": "MIT",
        "category": "boundary_off_by_one",
        "split": "development",
        "task_type": "direct_file_control",
        "target_file": "src/urllib3/_collections.py",
        "failing_test_name": "test_header_dict_bytes_key_lookup",
        "test_command": ("python3", "-m", "unittest", "test.test_collections", "-k", "test_header_dict_bytes_key_lookup"),
        "defect_description": "HTTPHeaderDict operations fail to normalize bytes keys consistently during boundary mapping operations and dictionary protocol interactions.",
        "reference_fix_description": "In src/urllib3/_collections.py, ensure bytes keys are decoded or normalized consistently in mapping methods.",
        "provenance": "PR #3653 / Commit b8f512b225c99c552f461c5a8ed250652c41ee93 (Enable more operations with HTTPHeaderDict using bytes keys)",
        "grader_status": "candidate_preregistered",
        "prior_evaluation_exposure": (),
    },

    # Category 2: Type Validation (3 tasks)
    "rsa-assert-int-bool": {
        "task_id": "rsa-assert-int-bool",
        "repo": "python-rsa",
        "upstream": BENCHMARK_REPO_UPSTREAM,
        "commit": BENCHMARK_REPO_COMMIT,
        "parent_commit": "63772a68c3cd74b8714302f33d1ac13ec1a1fa52",
        "issue_or_pr": "Upstream commit 42b0e14ffb",
        "license": BENCHMARK_REPO_LICENSE,
        "category": "type_validation",
        "split": "development",
        "task_type": "direct_file_control",
        "target_file": "rsa/core.py",
        "failing_test_name": "test_assert_int_rejects_bool",
        "test_command": ("python3", "-m", "unittest", "tests.test_integers", "-k", "test_assert_int_rejects_bool"),
        "defect_description": "In rsa/core.py, assert_int validates that arguments are integers. Because bool is a subclass of int in Python, boolean values incorrectly pass validation.",
        "reference_fix_description": "In rsa/core.py, check isinstance(var, bool) and raise TypeError before checking isinstance(var, int).",
        "provenance": "python-rsa upstream bugfix / tests/test_integers.py:test_assert_int_rejects_bool",
        "grader_status": "integrated_executable",
        "prior_evaluation_exposure": (
            "stage7_pilot_run",
            "stage7_cost_benchmark_run",
            "stage7_5_verified_repair_run",
            "stage7_6_reliability_ablation_run",
            "stage8a_navigation_ablation_run",
            "stage8b_repair_reliability_run",
            "stage8b1_structured_editing_run",
            "stage8b2_small_model_reliability_run",
            "stage9a_stronger_model_baseline_run",
            "stage9a1_stronger_model_baseline_run",
            "stage9b_navigation_cost_pilot_run",
            "stage10a_adaptive_recovery_pilot_run",
            "stage10b_development_pilot_run",
        ),
    },
    "click-choice-normalization": {
        "task_id": "click-choice-normalization",
        "repo": "click",
        "upstream": "https://github.com/pallets/click",
        "commit": "32ae2acd3474a57d2450ea849545b2e1258bf76a",
        "parent_commit": "bee33141650ce7c91551f5fac9ebfb0c8fca473e",
        "issue_or_pr": "Commit 32ae2acd34",
        "license": "BSD-3-Clause",
        "category": "type_validation",
        "split": "validation",
        "task_type": "navigation_sensitive",
        "target_file": "src/click/types.py",
        "failing_test_name": "test_choice_shell_complete_enum",
        "test_command": ("python3", "-m", "unittest", "tests.test_types", "-k", "test_choice_shell_complete_enum"),
        "defect_description": "In click.Choice shell autocomplete, enum choice instances are converted directly to string representations like 'MyEnum.val' instead of using normalized choice strings.",
        "reference_fix_description": "In src/click/types.py, update shell_complete() to pass choices through normalize_choice().",
        "provenance": "Commit 32ae2acd3474a57d2450ea849545b2e1258bf76a (choice shell autocompletion to use normalize_choice)",
        "grader_status": "candidate_preregistered",
        "prior_evaluation_exposure": (),
    },
    "marshmallow-email-idn": {
        "task_id": "marshmallow-email-idn",
        "repo": "marshmallow",
        "upstream": "https://github.com/marshmallow-code/marshmallow",
        "commit": "f07eadc87dfac25ed505d5cd9d186920f2682733",
        "parent_commit": "4acb783c73130f762aa5b0df6b65ff7685d5ff2c",
        "issue_or_pr": "PR #2937",
        "license": "MIT",
        "category": "type_validation",
        "split": "holdout",
        "task_type": "navigation_sensitive",
        "target_file": "src/marshmallow/validate.py",
        "failing_test_name": "test_email_validator_accepts_idn",
        "test_command": ("python3", "-m", "unittest", "tests.test_validate", "-k", "test_email_validator_accepts_idn"),
        "defect_description": "The Email validator rejects valid internationalized domain names (IDNs) in email addresses because the validation pattern assumes strictly ASCII domain labels.",
        "reference_fix_description": "In src/marshmallow/validate.py, decode domain parts or apply IDN punycode normalization before email pattern matching.",
        "provenance": "PR #2937 / Commit f07eadc87dfac25ed505d5cd9d186920f2682733 (Fix validate.Email to accept IDNs)",
        "grader_status": "candidate_preregistered",
        "prior_evaluation_exposure": (),
    },

    # Category 3: State Mutation / Lease Leak (3 tasks)
    "tinydb-queries-matches-flags": {
        "task_id": "tinydb-queries-matches-flags",
        "repo": "tinydb",
        "upstream": TINYDB_REPO_UPSTREAM,
        "commit": TINYDB_REPO_COMMIT,
        "parent_commit": "b8ffbfece5a4ddf382ae8db52896173511946279",
        "issue_or_pr": "Upstream commit 429b27a513",
        "license": TINYDB_REPO_LICENSE,
        "category": "state_mutation_lease_leak",
        "split": "validation",
        "task_type": "navigation_sensitive",
        "target_file": "tinydb/queries.py",
        "failing_test_name": "test_matches_query_hash_includes_flags",
        "test_command": ("python3", "-m", "unittest", "tests.test_queries", "-k", "test_matches_query_hash_includes_flags"),
        "defect_description": "In TinyDB, Query.matches omits regex compilation flags from the internal hash tuple, causing query instances with identical patterns but different flags to collide in cache comparisons.",
        "reference_fix_description": "In tinydb/queries.py, include flags parameter in Query.matches _generate_test hash tuple.",
        "provenance": "tinydb query cache hash tuple / tests/test_queries.py:test_matches_query_hash_includes_flags",
        "grader_status": "integrated_executable",
        "prior_evaluation_exposure": (),
    },
    "requests-headers-mutability": {
        "task_id": "requests-headers-mutability",
        "repo": "requests",
        "upstream": "https://github.com/psf/requests",
        "commit": "e511bc72777a94c45d004e010c597925092e1efe",
        "parent_commit": "5691f596134c2feb121e595c77a0178921fcce61",
        "issue_or_pr": "PR #7431",
        "license": "Apache-2.0",
        "category": "state_mutation_lease_leak",
        "split": "validation",
        "task_type": "navigation_sensitive",
        "target_file": "src/requests/models.py",
        "failing_test_name": "test_prepared_request_headers_in_place_mutation",
        "test_command": ("python3", "-m", "unittest", "tests.test_requests", "-k", "test_prepared_request_headers_in_place_mutation"),
        "defect_description": "PreparedRequest.prepare_headers modifies user-provided mutable headers mappings in place, leaking internal header state and mutations to the caller.",
        "reference_fix_description": "In src/requests/models.py, make a shallow copy of headers before mutating or normalizing entries.",
        "provenance": "PR #7431 / Commit e511bc72777a94c45d004e010c597925092e1efe (Fix mutability issues with headers input types)",
        "grader_status": "candidate_preregistered",
        "prior_evaluation_exposure": (),
    },
    "requests-session-hooks-copy": {
        "task_id": "requests-session-hooks-copy",
        "repo": "requests",
        "upstream": "https://github.com/psf/requests",
        "commit": "b684dcb9bbf3aa557d1238e72062c4a29737dd1c",
        "parent_commit": "dc9dbdfb3434c6e58d48fd102f93e5342308817e",
        "issue_or_pr": "PR #7425",
        "license": "Apache-2.0",
        "category": "state_mutation_lease_leak",
        "split": "holdout",
        "task_type": "navigation_sensitive",
        "target_file": "src/requests/sessions.py",
        "failing_test_name": "test_session_hooks_type_shallow_copy",
        "test_command": ("python3", "-m", "unittest", "tests.test_requests", "-k", "test_session_hooks_type_shallow_copy"),
        "defect_description": "Session initialization copies hook collections shallowly, allowing modifications to one Session instance's hooks to mutate shared hook lists.",
        "reference_fix_description": "In src/requests/sessions.py, ensure hook collections are deeply copied or newly allocated during session init.",
        "provenance": "PR #7425 / Commit b684dcb9bbf3aa557d1238e72062c4a29737dd1c (sessions: fix hooks type)",
        "grader_status": "candidate_preregistered",
        "prior_evaluation_exposure": (),
    },

    # Category 4: Contract / Interface Incompatibility (4 tasks)
    "requests-encode-files-getattr": {
        "task_id": "requests-encode-files-getattr",
        "repo": "requests",
        "upstream": "https://github.com/psf/requests",
        "commit": "6f205ff422bccd5e4c4fc0b64c5f3e7df5181db6",
        "parent_commit": "661970d171d9c3e12e4c789c4768db647d8c4da0",
        "issue_or_pr": "PR #7502",
        "license": "Apache-2.0",
        "category": "contract_interface_incompatibility",
        "split": "development",
        "task_type": "navigation_sensitive",
        "target_file": "src/requests/models.py",
        "failing_test_name": "test_encode_files_custom_getattr_file_wrapper",
        "test_command": ("python3", "-m", "unittest", "tests.test_requests", "-k", "test_encode_files_custom_getattr_file_wrapper"),
        "defect_description": "The _encode_files function checks file wrapper capabilities using hasattr without guarding against dynamic __getattr__ wrappers that raise unexpected exceptions on missing attributes.",
        "reference_fix_description": "In src/requests/models.py, use safe attribute lookup guarding against arbitrary exception propagation in dynamic file wrappers.",
        "provenance": "PR #7502 / Commit 6f205ff422bccd5e4c4fc0b64c5f3e7df5181db6 (Fix _encode_files detection for __getattr__-based file wrappers)",
        "grader_status": "candidate_preregistered",
        "prior_evaluation_exposure": (),
    },
    "marshmallow-schema-nested-many": {
        "task_id": "marshmallow-schema-nested-many",
        "repo": "marshmallow",
        "upstream": "https://github.com/marshmallow-code/marshmallow",
        "commit": "2bf3ae6ac656c977ec10808b5eb0e7480ced0311",
        "parent_commit": "c860f56d7b7232037c1e1636e499b0d15cb671cc",
        "issue_or_pr": "PR #2854",
        "license": "MIT",
        "category": "contract_interface_incompatibility",
        "split": "holdout",
        "task_type": "navigation_sensitive",
        "target_file": "src/marshmallow/fields.py",
        "failing_test_name": "test_nested_many_consistency",
        "test_command": ("python3", "-m", "unittest", "tests.test_fields", "-k", "test_nested_many_consistency"),
        "defect_description": "Nested fields instantiated with many=True produce inconsistent validation structures when nested schemas contain field-level validation errors.",
        "reference_fix_description": "In src/marshmallow/fields.py, align error aggregation structure for Nested(many=True) with collection deserialization standards.",
        "provenance": "PR #2854 / Commit 2bf3ae6ac656c977ec10808b5eb0e7480ced0311 (feat: improve consistency of many arg with nested schema)",
        "grader_status": "candidate_preregistered",
        "prior_evaluation_exposure": (),
    },
    "urllib3-recentlyusedcontainer-key": {
        "task_id": "urllib3-recentlyusedcontainer-key",
        "repo": "urllib3",
        "upstream": "https://github.com/urllib3/urllib3",
        "commit": "2aa7e9c35234a90a1ce09b84dc7b706a6d604674",
        "parent_commit": "5feb993421a48a508bc70c78e745337cc6415265",
        "issue_or_pr": "Issue #5346 / PR #5347",
        "license": "MIT",
        "category": "contract_interface_incompatibility",
        "split": "validation",
        "task_type": "navigation_sensitive",
        "target_file": "src/urllib3/_collections.py",
        "failing_test_name": "test_recently_used_container_preserves_stored_key",
        "test_command": ("python3", "-m", "unittest", "test.test_collections", "-k", "test_recently_used_container_preserves_stored_key"),
        "defect_description": "RecentlyUsedContainer.__getitem__ pops and re-inserts the accessed item, replacing the stored key with the caller's query key and corrupting cached container keys.",
        "reference_fix_description": "In src/urllib3/_collections.py, update access order via move_to_end() to preserve original stored keys and avoid re-insertion.",
        "provenance": "PR #5347 / Commit 2aa7e9c35234a90a1ce09b84dc7b706a6d604674 (Keep the stored key in RecentlyUsedContainer lookups)",
        "grader_status": "candidate_preregistered",
        "prior_evaluation_exposure": (),
    },
    "urllib3-redirect-cross-origin-host": {
        "task_id": "urllib3-redirect-cross-origin-host",
        "repo": "urllib3",
        "upstream": "https://github.com/urllib3/urllib3",
        "commit": "01cd60b539f808a65e9c5aa93db1c48292432176",
        "parent_commit": "e349d97f2bf234b95d5dd9e689d056a521dfc3b0",
        "issue_or_pr": "PR #5126",
        "license": "MIT",
        "category": "contract_interface_incompatibility",
        "split": "holdout",
        "task_type": "recovery_infeasible_control",
        "target_file": "src/urllib3/poolmanager.py",
        "failing_test_name": "test_cross_origin_redirect_strips_host_header",
        "test_command": ("python3", "-m", "unittest", "test.test_poolmanager", "-k", "test_cross_origin_redirect_strips_host_header"),
        "defect_description": "When following HTTP redirects across origins, PoolManager evaluates cross-origin status against the current connection pool host instead of the original request URL, causing improper Host header retention.",
        "reference_fix_description": "In src/urllib3/poolmanager.py, evaluate redirect origin against the original request URL.",
        "provenance": "PR #5126 / Commit 01cd60b539f808a65e9c5aa93db1c48292432176 (Fix redirect origin checks and Host header handling)",
        "grader_status": "candidate_preregistered",
        "prior_evaluation_exposure": (),
    },

    # Category 5: Configuration / Parsing Edge Cases (3 tasks)
    "click-show-envvar-sequence": {
        "task_id": "click-show-envvar-sequence",
        "repo": "click",
        "upstream": "https://github.com/pallets/click",
        "commit": "8c73ff134480f436faa0d041bd19aaf949aac22c",
        "parent_commit": "bb695aaecdef95832d167fc1d508921745aa824e",
        "issue_or_pr": "PR #3884",
        "license": "BSD-3-Clause",
        "category": "configuration_parsing_edge_cases",
        "split": "development",
        "task_type": "direct_file_control",
        "target_file": "src/click/core.py",
        "failing_test_name": "test_show_envvar_sequence_formatting",
        "test_command": ("python3", "-m", "unittest", "tests.test_core", "-k", "test_show_envvar_sequence_formatting"),
        "defect_description": "In click Parameter help formatting, show_envvar formats sequence envvars by printing raw tuple/list representations or empty placeholders when an envvar sequence is empty.",
        "reference_fix_description": "In src/click/core.py, join sequence envvar names with delimiter or suppress display when empty.",
        "provenance": "PR #3884 / Commit 8c73ff134480f436faa0d041bd19aaf949aac22c (Fix show_envvar output for a sequence or an empty envvar)",
        "grader_status": "candidate_preregistered",
        "prior_evaluation_exposure": (),
    },
    "marshmallow-url-fragment-empty-path": {
        "task_id": "marshmallow-url-fragment-empty-path",
        "repo": "marshmallow",
        "upstream": "https://github.com/marshmallow-code/marshmallow",
        "commit": "902f99c4151d1f0c4c3b8e8dfbafc7b6a76aeaa6",
        "parent_commit": "3207be31474530f7c0685dfbd7b4faca5b35fbf5",
        "issue_or_pr": "PR #3016",
        "license": "MIT",
        "category": "configuration_parsing_edge_cases",
        "split": "validation",
        "task_type": "navigation_sensitive",
        "target_file": "src/marshmallow/validate.py",
        "failing_test_name": "test_url_validator_accepts_fragment_empty_path",
        "test_command": ("python3", "-m", "unittest", "tests.test_validate", "-k", "test_url_validator_accepts_fragment_empty_path"),
        "defect_description": "The URL validator regex rejects URLs that specify a fragment immediately following host without an explicit path separator (e.g., http://example.com#fragment).",
        "reference_fix_description": "In src/marshmallow/validate.py, update the URL regex pattern so fragment match does not require a non-empty path.",
        "provenance": "PR #3016 / Commit 902f99c4151d1f0c4c3b8e8dfbafc7b6a76aeaa6 (Fix URL validator rejecting a fragment after an empty path)",
        "grader_status": "candidate_preregistered",
        "prior_evaluation_exposure": (),
    },
    "requests-content-type-parse": {
        "task_id": "requests-content-type-parse",
        "repo": "requests",
        "upstream": "https://github.com/psf/requests",
        "commit": "f0198e6dfc431a2293dc16e1b1e8fcddc910a7f3",
        "parent_commit": "bc7dd0fc4d56e808bcdd85ac2d797b3107c89259",
        "issue_or_pr": "PR #7309",
        "license": "Apache-2.0",
        "category": "configuration_parsing_edge_cases",
        "split": "holdout",
        "task_type": "navigation_sensitive",
        "target_file": "src/requests/utils.py",
        "failing_test_name": "test_parse_content_type_malformed_header",
        "test_command": ("python3", "-m", "unittest", "tests.test_utils", "-k", "test_parse_content_type_malformed_header"),
        "defect_description": "In requests.utils, parsing malformed Content-Type header values containing irregular delimiter patterns raises unhandled ValueErrors.",
        "reference_fix_description": "In src/requests/utils.py, add boundary guards when splitting header parameters to gracefully handle malformed tokens.",
        "provenance": "PR #7309 / Commit f0198e6dfc431a2293dc16e1b1e8fcddc910a7f3 (Fix malformed value parsing for Content-Type)",
        "grader_status": "candidate_preregistered",
        "prior_evaluation_exposure": (),
    },

    # Category 6: Resource Teardown / Cleanup (3 tasks)
    "click-short-help-abbreviation": {
        "task_id": "click-short-help-abbreviation",
        "repo": "click",
        "upstream": "https://github.com/pallets/click",
        "commit": "70689853e39c30e36eb0d83d586cc914a74db9d3",
        "parent_commit": "d036881798e34289a49b18a5c550c7cf687e5a7a",
        "issue_or_pr": "PR #3865",
        "license": "BSD-3-Clause",
        "category": "resource_teardown_cleanup",
        "split": "holdout",
        "task_type": "navigation_sensitive",
        "target_file": "src/click/core.py",
        "failing_test_name": "test_short_help_sentence_abbreviation",
        "test_command": ("python3", "-m", "unittest", "tests.test_core", "-k", "test_short_help_sentence_abbreviation"),
        "defect_description": "In click help extraction, short help sentence extraction splits help text on periods within common abbreviations like 'e.g.' or 'i.e.', truncating command summaries prematurely.",
        "reference_fix_description": "In src/click/core.py, ignore sentence termination periods when part of common latin abbreviation patterns.",
        "provenance": "PR #3865 / Commit 70689853e39c30e36eb0d83d586cc914a74db9d3 (Fix short help abbreviation)",
        "grader_status": "candidate_preregistered",
        "prior_evaluation_exposure": (),
    },
    "click-command-interrupt-race": {
        "task_id": "click-command-interrupt-race",
        "repo": "click",
        "upstream": "https://github.com/pallets/click",
        "commit": "00f257bb8e714064bea16425007543bbc0800445",
        "parent_commit": "b47c0529e99129d4785fecc2cb39a8ec8b4aa5f8",
        "issue_or_pr": "PR #3818",
        "license": "BSD-3-Clause",
        "category": "resource_teardown_cleanup",
        "split": "holdout",
        "task_type": "recovery_infeasible_control",
        "target_file": "src/click/core.py",
        "failing_test_name": "test_keyboard_interrupt_resource_race",
        "test_command": ("python3", "-m", "unittest", "tests.test_core", "-k", "test_keyboard_interrupt_resource_race"),
        "defect_description": "In Command.main(), a race condition occurs when KeyboardInterrupt is received while flushing output streams during teardown, leaving streams unflushed or descriptors half-closed.",
        "reference_fix_description": "In src/click/core.py, catch KeyboardInterrupt during stream flush operations and ensure safe exit.",
        "provenance": "PR #3818 / Commit 00f257bb8e714064bea16425007543bbc0800445 (Fix race condition on KeyboardInterrupt in Command.main())",
        "grader_status": "candidate_preregistered",
        "prior_evaluation_exposure": (),
    },
    "urllib3-gzip-multimember-bounded": {
        "task_id": "urllib3-gzip-multimember-bounded",
        "repo": "urllib3",
        "upstream": "https://github.com/urllib3/urllib3",
        "commit": "fdbc9b7007b69458439df1d374839cd96308568a",
        "parent_commit": "c5347bbd39203d68d7b0e3ffb83ced3e3b4b9109",
        "issue_or_pr": "PR #5315",
        "license": "MIT",
        "category": "resource_teardown_cleanup",
        "split": "holdout",
        "task_type": "navigation_sensitive",
        "target_file": "src/urllib3/response.py",
        "failing_test_name": "test_gzip_multimember_bounded_read",
        "test_command": ("python3", "-m", "unittest", "test.test_response", "-k", "test_gzip_multimember_bounded_read"),
        "defect_description": "In GzipDecoder, multi-member gzip streams fail decompression when reading bounded chunks that cross member boundaries, raising unexpected decompression errors.",
        "reference_fix_description": "In src/urllib3/response.py, preserve decompressor state and unconsumed stream data across member boundaries during bounded reads.",
        "provenance": "PR #5315 / Commit fdbc9b7007b69458439df1d374839cd96308568a (Fix gzip multi-member decoding after a bounded read)",
        "grader_status": "candidate_preregistered",
        "prior_evaluation_exposure": (),
    },
}


RETIRED_PROSPECTIVE_TASKS = {
    "requests-headers-mutability": "upstream PR #7431 changes type annotations",
    "requests-session-hooks-copy": "upstream PR #7425 changes the hooks type annotation",
}

# Stage 10D records remain available for historical audit. Use this revision for new work.
PROSPECTIVE_TASK_SPECIFICATIONS_V2: dict[str, dict[str, Any]] = {
    task_id: dict(task)
    for task_id, task in PROSPECTIVE_20_TASK_SPECIFICATIONS.items()
    if task_id not in RETIRED_PROSPECTIVE_TASKS
}
PROSPECTIVE_TASK_SPECIFICATIONS_V2["tinydb-queries-matches-flags"][
    "prior_evaluation_exposure"
] = TINYDB_MATCHES_EXPOSURE
PROSPECTIVE_TASK_SPECIFICATIONS_V2["requests-encode-files-getattr"].update(
    defect_description=(
        "Multipart request preparation rejects file wrappers that provide read through "
        "dynamic attribute forwarding, including a named temporary file on CPython 3.12."
    ),
    reference_fix_description=(
        "Recognize a dynamically provided read method when preparing multipart uploads."
    ),
)
PROSPECTIVE_TASK_SPECIFICATIONS_V2["requests-redirect-history-cycle"] = {
    "task_id": "requests-redirect-history-cycle",
    "repo": "requests",
    "upstream": "https://github.com/psf/requests",
    "commit": "ef439eb779c1eba7cbdeeeb302b11e1e061b4b7d",
    "parent_commit": "cbce031327be4f1b4b5fd041ff4dcaa8efa2ce53",
    "issue_or_pr": "PR #7328 / Issue #6295",
    "license": "Apache-2.0",
    "category": "state_mutation_lease_leak",
    "split": "validation",
    "task_type": "navigation_sensitive",
    "target_file": "src/requests/sessions.py",
    "defect_description": (
        "In a multi-step request, an intermediate response's history can contain that same "
        "response. Each response's history should contain only earlier responses."
    ),
    "reference_fix_description": (
        "Take a snapshot of redirect history before appending the current response."
    ),
    "provenance": "PR #7328, merged upstream fix for response history self-reference",
    "prior_evaluation_exposure": (),
}

for task_id, method in GRADERS.items():
    PROSPECTIVE_TASK_SPECIFICATIONS_V2[task_id].update(
        failing_test_name=method, test_command=(), grader_status="offline_audit_only"
    )


def validate_split_isolation(tasks: Sequence[Any], *, allow_legacy: bool = False) -> list[str]:
    """Verify that benchmark task splits are mutually exclusive and holdout tasks are uncontaminated."""
    violations: list[str] = []
    seen_ids: set[str] = set()
    valid_splits = {"training", "development", "validation", "holdout"}

    for t in tasks:
        task_id = t["task_id"] if isinstance(t, dict) else getattr(t, "task_id", "")
        split = t.get("split", "") if isinstance(t, dict) else getattr(t, "split", "")
        exposures = (
            (t.get("prior_evaluation_exposure") if isinstance(t, dict) else getattr(t, "prior_evaluation_exposure", ()))
            or TASK_AUDIT_CLASSIFICATIONS.get(task_id, {}).get("prior_evaluation_exposure", ())
        )

        if task_id in seen_ids:
            violations.append(f"Duplicate task ID '{task_id}' across splits")
        seen_ids.add(task_id)

        if split not in valid_splits:
            violations.append(f"Task '{task_id}' has unrecognized split '{split}'")

        if not allow_legacy and task_id in RETIRED_PROSPECTIVE_TASKS:
            reason = RETIRED_PROSPECTIVE_TASKS[task_id]
            violations.append(f"Task '{task_id}' was retired from prospective evaluation: {reason}")

        if split == "holdout" and not allow_legacy:
            if exposures:
                violations.append(
                    f"Holdout task '{task_id}' is contaminated by prior evaluation exposures: {exposures}"
                )
            if task_id in ("rsa-int2bytes-fill-size", "rsa-assert-int-bool"):
                violations.append(
                    f"Task '{task_id}' is permanently barred from holdout split due to extensive historical exposure"
                )

    return violations


