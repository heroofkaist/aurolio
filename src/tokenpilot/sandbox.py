"""Process sandbox for running untrusted test code (macOS ``sandbox-exec``).

The profile denies network access, denies reads under the user's home directory,
and allows writes only inside the given directories. On platforms without
``sandbox-exec`` the prefix is empty and the caller gets no isolation, which is
reported by ``sandbox_available``.
"""

from __future__ import annotations

import json
import sys
from collections.abc import Sequence
from pathlib import Path

SANDBOX_EXEC = Path("/usr/bin/sandbox-exec")


def sandbox_available() -> bool:
    return sys.platform == "darwin" and SANDBOX_EXEC.exists()


def sandbox_prefix(write_dirs: Sequence[Path]) -> list[str]:
    if not sandbox_available():
        return []
    home = json.dumps(str(Path.home().resolve()))
    rules = [
        "(version 1)",
        "(allow default)",
        "(deny network*)",
        f"(deny file-read* (subpath {home}))",
        "(deny file-write*)",
        '(allow file-write* (literal "/dev/null"))',
    ]
    rules += [f"(allow file-write* (subpath {json.dumps(str(Path(d).resolve()))}))" for d in write_dirs]
    return [str(SANDBOX_EXEC), "-p", " ".join(rules)]


def untrusted_python_command(command: Sequence[str]) -> list[str]:
    """Replace a leading ``python3`` with the real interpreter, without site-packages."""
    if command and command[0] == "python3":
        return [str(Path(sys.executable).resolve()), "-S", *command[1:]]
    return list(command)
