"""Content-addressed, read-only copies of an experiment corpus."""
from __future__ import annotations

import hashlib
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class _SnapshotFile:
    name: str
    content: bytes


@dataclass(frozen=True)
class EnvironmentSnapshot:
    content_hash: str
    _files: tuple[_SnapshotFile, ...]

    @classmethod
    def capture(cls, corpus: Path) -> EnvironmentSnapshot:
        root = corpus.resolve(strict=True)
        if not root.is_dir():
            raise ValueError("corpus must be a directory")
        files: list[_SnapshotFile] = []
        digest = hashlib.sha256()
        for path in sorted(root.glob("*.md"), key=lambda item: item.name):
            if path.is_symlink() or not path.is_file():
                raise ValueError("corpus files must be regular files, not symlinks")
            content = path.read_bytes()
            name = path.name.encode("utf-8")
            digest.update(len(name).to_bytes(8, "big"))
            digest.update(name)
            digest.update(len(content).to_bytes(8, "big"))
            digest.update(content)
            files.append(_SnapshotFile(path.name, content))
        if not files:
            raise ValueError(f"Empty environment: {root}")
        return cls(digest.hexdigest(), tuple(files))

    def materialize(self, destination: Path) -> Path:
        if destination.exists() and any(destination.iterdir()):
            raise FileExistsError("snapshot destination must be empty")
        destination.mkdir(parents=True, exist_ok=True)
        for item in self._files:
            target = destination / item.name
            target.write_bytes(item.content)
            target.chmod(0o444)
        return destination

    def verify(self, corpus: Path) -> bool:
        try:
            return self.capture(corpus).content_hash == self.content_hash
        except (OSError, ValueError):
            return False
