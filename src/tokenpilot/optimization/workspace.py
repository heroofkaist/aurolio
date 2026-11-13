"""Bounded, content-addressed snapshots for safe optimization inputs."""
from __future__ import annotations

import hashlib
import os
import re
from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path

_SUPPORTED_SUFFIXES = {".md", ".rst", ".txt", ".py", ".json", ".toml", ".yaml", ".yml"}
_EXCLUDED_COMPONENTS = {
    "answer",
    "answers",
    "eval",
    "evaluation",
    "grader",
    "graders",
    "grading",
    "holdout",
    "test",
    "tests",
    "validation",
}
_SENSITIVE_NAMES = {
    ".env",
    "credentials",
    "id_rsa",
    "private_key",
    "secrets",
}
_SECRET_PATTERNS = (
    re.compile(r"-----BEGIN (?:[A-Z ]+ )?PRIVATE KEY-----"),
    re.compile(r"\bsk-ant-[A-Za-z0-9_-]{20,}\b"),
    re.compile(r"\bgh[pousr]_[A-Za-z0-9]{20,}\b"),
    re.compile(r"\bAKIA[0-9A-Z]{16}\b"),
    re.compile(
        r"\b(?:api[_-]?key|password|secret|access[_-]?token)\b"
        r"\s*[:=]\s*['\"]?[A-Za-z0-9_./+=-]{16,}",
        re.IGNORECASE,
    ),
)


@dataclass(frozen=True)
class WorkspaceFile:
    path: str
    content: bytes
    size_bytes: int
    suffix: str


@dataclass(frozen=True)
class WorkspaceSnapshot:
    content_hash: str
    files: tuple[WorkspaceFile, ...]

    @classmethod
    def capture(
        cls,
        root: Path,
        *,
        max_files: int = 1000,
        max_file_bytes: int = 1_000_000,
        max_total_bytes: int = 10_000_000,
        max_scan_entries: int = 10_000,
    ) -> WorkspaceSnapshot:
        if root.is_symlink():
            raise ValueError("workspace root must not be a symlink")
        resolved_root = root.resolve(strict=True)
        if not resolved_root.is_dir():
            raise ValueError("workspace root must be a directory")
        for name, value in (
            ("max_files", max_files),
            ("max_file_bytes", max_file_bytes),
            ("max_total_bytes", max_total_bytes),
            ("max_scan_entries", max_scan_entries),
        ):
            if type(value) is not int or value < 1:
                raise ValueError(f"{name} must be a positive integer")

        candidates = _walk_files(resolved_root, max_scan_entries)
        files: list[WorkspaceFile] = []
        total_bytes = 0
        for path in candidates:
            relative = path.relative_to(resolved_root)
            if _excluded_path(relative):
                continue
            if path.suffix.lower() not in _SUPPORTED_SUFFIXES:
                continue
            if path.is_symlink():
                raise ValueError("workspace files must not be symlinks")
            stat = path.stat(follow_symlinks=False)
            if not path.is_file() or stat.st_size > max_file_bytes:
                if stat.st_size > max_file_bytes:
                    raise ValueError(f"workspace file exceeds max_file_bytes: {relative.as_posix()}")
                continue
            content = path.read_bytes()
            try:
                text = content.decode("utf-8")
            except UnicodeDecodeError:
                continue
            if "\x00" in text or _contains_secret(text):
                continue
            files.append(
                WorkspaceFile(
                    path=relative.as_posix(),
                    content=content,
                    size_bytes=len(content),
                    suffix=path.suffix.lower(),
                )
            )
            total_bytes += len(content)
            if len(files) > max_files:
                raise ValueError("workspace exceeds max_files")
            if total_bytes > max_total_bytes:
                raise ValueError("workspace exceeds max_total_bytes")

        if not files:
            raise ValueError("workspace has no eligible text files")
        digest = hashlib.sha256()
        for item in files:
            name = item.path.encode("utf-8")
            digest.update(len(name).to_bytes(8, "big"))
            digest.update(name)
            digest.update(len(item.content).to_bytes(8, "big"))
            digest.update(item.content)
        return cls(digest.hexdigest(), tuple(files))


def _walk_files(root: Path, max_scan_entries: int) -> Iterator[Path]:
    pending = [root]
    scanned = 0
    while pending:
        directory = pending.pop()
        with os.scandir(directory) as scan:
            entries = []
            for entry in scan:
                scanned += 1
                if scanned > max_scan_entries:
                    raise ValueError("workspace exceeds max_scan_entries")
                entries.append(entry)
        entries.sort(key=lambda entry: entry.name)
        children: list[Path] = []
        for entry in entries:
            if entry.is_symlink():
                raise ValueError("workspace must not contain symlinks")
            path = Path(entry.path)
            if entry.is_dir(follow_symlinks=False):
                if not entry.name.startswith(".") and entry.name.lower() not in _EXCLUDED_COMPONENTS:
                    children.append(path)
            elif entry.is_file(follow_symlinks=False):
                yield path
        pending.extend(reversed(children))


def _excluded_path(relative: Path) -> bool:
    parts = relative.parts
    if any(part.startswith(".") or part.lower() in _EXCLUDED_COMPONENTS for part in parts):
        return True
    name = relative.name.lower()
    if name in _SENSITIVE_NAMES or name.startswith(".env."):
        return True
    return any(marker in name for marker in ("answer", "grader", "secret", "credential"))


def _contains_secret(text: str) -> bool:
    return any(pattern.search(text) for pattern in _SECRET_PATTERNS)
