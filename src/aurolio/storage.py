"""Local persistence for one Aurolio installation."""

import sqlite3
from contextlib import contextmanager
from pathlib import Path

SCHEMA = """
CREATE TABLE IF NOT EXISTS baseline (
    workspace TEXT, workload TEXT, revision TEXT, model TEXT, task_id TEXT,
    success INTEGER, cost TEXT, overhead TEXT, tokens INTEGER, elapsed_ms REAL,
    PRIMARY KEY (workspace, workload, revision, model, task_id)
);
CREATE TABLE IF NOT EXISTS treatment (
    workspace TEXT, workload TEXT, revision TEXT, model TEXT, task_id TEXT,
    strategy TEXT, target TEXT, success INTEGER, cost TEXT, overhead TEXT,
    PRIMARY KEY (workspace, workload, revision, model, strategy, target, task_id)
);
CREATE TABLE IF NOT EXISTS quarantine (
    workspace TEXT, workload TEXT, revision TEXT, model TEXT, strategy TEXT, target TEXT,
    PRIMARY KEY (workspace, workload, revision, model, strategy, target)
);
CREATE TABLE IF NOT EXISTS experience (
    workspace TEXT, workload TEXT, revision TEXT, model TEXT, content TEXT,
    PRIMARY KEY (workspace, workload, revision, model)
);
CREATE TABLE IF NOT EXISTS activity (
    id INTEGER PRIMARY KEY, created_at TEXT DEFAULT CURRENT_TIMESTAMP,
    workload TEXT, strategy TEXT, success INTEGER, cost_usd TEXT, overhead_usd TEXT,
    tokens INTEGER, elapsed_ms REAL, gate_ms REAL, rolled_back INTEGER, cost_complete INTEGER
);
"""

READ_ACTIVITY = """
SELECT id, created_at, workload, strategy, success, cost_usd, overhead_usd,
       tokens, elapsed_ms, gate_ms, rolled_back, cost_complete FROM activity ORDER BY id DESC LIMIT ?
"""


@contextmanager
def connect(path: Path, *, read_only: bool = False):
    if read_only:
        connection = sqlite3.connect(path.resolve().as_uri() + "?mode=ro", uri=True)
    else:
        connection = sqlite3.connect(path)
    connection.row_factory = sqlite3.Row
    try:
        with connection:
            yield connection
    finally:
        connection.close()


def read_activity(path: Path, limit: int = 100) -> list[dict]:
    with connect(path, read_only=True) as connection:
        return [dict(row) for row in connection.execute(READ_ACTIVITY, (limit,))]


@contextmanager
def evaluation_lock(path: Path):
    # SQLite releases this sidecar lock if the evaluating process exits. The
    # telemetry database stays writable while the adapter is executing.
    lock_path = path.with_name(path.name + ".evaluation.sqlite")
    with connect(lock_path) as connection:
        connection.execute("BEGIN IMMEDIATE")
        yield
