"""Metadata-only repository navigation artifacts."""
from __future__ import annotations

import ast
import hashlib
import json
import re
from dataclasses import dataclass
from typing import Any

from .workspace import WorkspaceFile, WorkspaceSnapshot

_WORD = re.compile(r"[A-Za-z0-9_]+")
_ANSWER_TERMS = re.compile(r"\b(answer|expected|solution|grader)\b", re.IGNORECASE)


@dataclass(frozen=True)
class NavigationArtifact:
    transform: str
    parent_hash: str
    artifact_hash: str
    parameters: dict[str, Any]
    payload: dict[str, Any]


def build_metadata_catalog(
    snapshot: WorkspaceSnapshot,
    *,
    ranking: str | None = None,
) -> NavigationArtifact:
    if ranking is not None and (
        not isinstance(ranking, str)
        or ranking not in {"keyword_overlap", "filename_overlap"}
    ):
        raise ValueError("ranking must be keyword_overlap or filename_overlap")
    entries = [_metadata_entry(item) for item in snapshot.files]
    payload = {"schema_version": 1, "entries": entries}
    parameters: dict[str, Any] = {}
    if ranking is not None:
        payload["ranking"] = ranking
        parameters = {"ranking": ranking}
    return _artifact("metadata_catalog", snapshot.content_hash, parameters, payload)


def build_navigation_map(
    snapshot: WorkspaceSnapshot,
    *,
    match_policy: str | None = None,
) -> NavigationArtifact:
    if match_policy is not None and (
        not isinstance(match_policy, str) or match_policy not in {"any", "all"}
    ):
        raise ValueError("match_policy must be any or all")
    catalog = build_metadata_catalog(snapshot)
    postings: dict[str, set[str]] = {}
    for entry in catalog.payload["entries"]:
        for term in entry["search_terms"]:
            postings.setdefault(term, set()).add(entry["path"])
    payload = {
        "schema_version": 1,
        "entries": [
            {"term": term, "paths": sorted(paths)}
            for term, paths in sorted(postings.items())
        ],
    }
    parameters: dict[str, Any] = {}
    if match_policy is not None:
        payload["match_policy"] = match_policy
        parameters = {"match_policy": match_policy}
    return _artifact("navigation_map", snapshot.content_hash, parameters, payload)


def search_metadata(artifact: NavigationArtifact, query: str) -> tuple[str, ...]:
    if artifact.transform != "metadata_catalog":
        raise ValueError("search_metadata requires a metadata_catalog artifact")
    query_terms = _terms(query)
    if not query_terms:
        return ()
    scored: list[tuple[int, str]] = []
    for entry in artifact.payload["entries"]:
        score = len(query_terms & set(entry["search_terms"]))
        if score:
            scored.append((score, entry["path"]))
    return tuple(path for _score, path in sorted(scored, key=lambda item: (-item[0], item[1])))


def _metadata_entry(item: WorkspaceFile) -> dict[str, Any]:
    headings: list[str] = []
    symbols: list[dict[str, Any]] = []
    if item.suffix in {".md", ".rst"}:
        for line in item.content.decode("utf-8").splitlines():
            match = re.match(r"^\s{0,3}#{1,6}\s+(.+?)\s*#*\s*$", line)
            if match and not _ANSWER_TERMS.search(match.group(1)):
                headings.append(match.group(1).strip())
    elif item.suffix == ".py":
        try:
            module = ast.parse(item.content.decode("utf-8"), filename=item.path)
        except SyntaxError:
            module = None
        if module is not None:
            symbols = _python_symbols(module)
    search_terms = _terms(
        " ".join(
            (
                item.path,
                *headings,
                *(symbol["name"] for symbol in symbols),
            )
        )
    )
    return {
        "path": item.path,
        "suffix": item.suffix,
        "size_bytes": item.size_bytes,
        "headings": headings,
        "symbols": symbols,
        "search_terms": sorted(search_terms),
    }


def _python_symbols(module: ast.Module) -> list[dict[str, Any]]:
    symbols: list[dict[str, Any]] = []
    for node in module.body:
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            symbols.append(_symbol(node.name, node.lineno, type(node).__name__))
            if isinstance(node, ast.ClassDef):
                for child in node.body:
                    if isinstance(child, (ast.FunctionDef, ast.AsyncFunctionDef)):
                        symbols.append(
                            _symbol(
                                f"{node.name}.{child.name}",
                                child.lineno,
                                type(child).__name__,
                            )
                        )
    return symbols


def _symbol(name: str, line: int, kind: str) -> dict[str, Any]:
    return {"name": name, "line": line, "kind": kind}


def _terms(text: str) -> set[str]:
    terms: set[str] = set()
    for token in _WORD.findall(text):
        expanded = re.sub(r"([a-z])([A-Z])", r"\1 \2", token).replace("_", " ")
        terms.update(
            part.lower()
            for part in expanded.split()
            if len(part) > 1 and not _ANSWER_TERMS.fullmatch(part)
        )
    return terms


def _artifact(
    transform: str,
    parent_hash: str,
    parameters: dict[str, Any],
    payload: dict[str, Any],
) -> NavigationArtifact:
    identity = {
        "transform": transform,
        "parent_hash": parent_hash,
        "parameters": parameters,
        "payload": payload,
    }
    canonical = json.dumps(identity, sort_keys=True, separators=(",", ":"))
    artifact_hash = hashlib.sha256(canonical.encode("utf-8")).hexdigest()
    return NavigationArtifact(
        transform=transform,
        parent_hash=parent_hash,
        artifact_hash=artifact_hash,
        parameters=parameters,
        payload=payload,
    )
