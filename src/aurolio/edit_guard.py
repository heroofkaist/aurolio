"""Edit guard for agent file edits (Stage 11B).

Small models often produce a multi-line replacement whose first line lands after
the existing indentation of the matched text while the following lines keep
their own indentation relative to column 0. The file no longer parses, the tests
cannot even import it, and a retry often repeats the same edit.

``guard_python_edit`` checks a proposed edit before it is written:

* an edit that changes nothing is rejected;
* for Python files that compiled before the edit, an edit that would stop the
  file from compiling is first retried with the continuation lines of the changed
  region re-indented to the block's indentation; if that version compiles it is
  used, otherwise the edit is rejected with the error line and nearby code;
* files that did not compile before, and non-Python files, are not judged.

The guard never changes an edit that already compiles.
"""

from __future__ import annotations

import os
from dataclasses import dataclass

EDIT_GUARD_VERSION = "stage11b-edit-guard-v1"


@dataclass(frozen=True)
class EditDecision:
    action: str  # "apply" | "reindented" | "reject"
    content: str | None
    category: str | None = None
    message: str = ""

    @property
    def accepted(self) -> bool:
        return self.action != "reject"


def _compiles(text: str, path: str) -> SyntaxError | None:
    try:
        compile(text, path, "exec", dont_inherit=True)
    except SyntaxError as error:
        return error
    except ValueError as error:  # null bytes
        return SyntaxError(str(error))
    return None


def _changed_region(before: str, after: str) -> tuple[int, int]:
    """Start and end offsets in ``after`` of the text that differs from ``before``."""
    prefix = len(os.path.commonprefix([before, after]))
    max_suffix = min(len(before), len(after)) - prefix
    suffix = 0
    while suffix < max_suffix and before[-1 - suffix] == after[-1 - suffix]:
        suffix += 1
    return prefix, len(after) - suffix


def repair_continuation_indentation(before: str, after: str) -> str | None:
    """Re-indent the continuation lines of the changed region to the block's indentation.

    The base indentation is the leading whitespace of the line where the change
    starts. Continuation lines that do not already start with it get it
    prepended; blank lines are left alone. Returns None when nothing would change.
    """
    start, end = _changed_region(before, after)
    if start >= end:
        return None
    line_start = after.rfind("\n", 0, start) + 1
    first_line = after[line_start: after.find("\n", line_start) if "\n" in after[line_start:] else len(after)]
    base = first_line[: len(first_line) - len(first_line.lstrip(" \t"))]
    if not base:
        return None
    first_break = after.find("\n", start)
    if first_break == -1 or first_break >= end:
        return None
    region_end = after.find("\n", end)
    region_end = len(after) if region_end == -1 else region_end
    lines = after[first_break + 1: region_end].split("\n")
    fixed = [line if not line.strip() or line.startswith(base) else base + line for line in lines]
    if fixed == lines:
        return None
    return after[: first_break + 1] + "\n".join(fixed) + after[region_end:]


def _excerpt(text: str, line: int | None, radius: int = 2) -> str:
    if not line:
        return ""
    lines = text.splitlines()
    low, high = max(1, line - radius), min(len(lines), line + radius)
    return "\n".join(f"{n:>4} {lines[n - 1]}" for n in range(low, high + 1))


def guard_python_edit(path: str, before: str, after: str) -> EditDecision:
    """Decide whether to write ``after`` in place of ``before`` for the file at ``path``."""
    if after == before:
        return EditDecision(
            "reject", None, "NO_OP_EDIT",
            f"This edit to {path} changes nothing: the replacement is identical to the existing text. "
            "Re-read the file and write the corrected code as the replacement.",
        )
    if not path.endswith(".py") or _compiles(before, path) is not None:
        return EditDecision("apply", after)
    error = _compiles(after, path)
    if error is None:
        return EditDecision("apply", after)
    repaired = repair_continuation_indentation(before, after)
    if repaired is not None and _compiles(repaired, path) is None:
        return EditDecision("reindented", repaired)
    kind = type(error).__name__
    excerpt = _excerpt(after, error.lineno)
    message = (
        f"This edit would break the syntax of {path}: {kind}: {error.msg} at line {error.lineno}. "
        "The file was not changed. Every line of the replacement must carry its full indentation."
    )
    if excerpt:
        message += f"\nThe edited code would read:\n{excerpt}"
    return EditDecision("reject", None, "EDIT_SYNTAX_ERROR", message)
