"""Offline toy agent and environment index experiment.

This is intentionally NOT an EnvOpt reproduction or a measure of API dollars.
The input 'token proxy' counts word/punctuation tokens in mock observations.
"""
from __future__ import annotations

import json
import re
import time
from dataclasses import asdict, dataclass
from pathlib import Path

STOPWORDS = {"what", "which", "the", "does", "is", "are", "for", "a", "an", "in", "of", "to", "our", "how", "much", "set", "on", "by"}


def tokens(s: str) -> set[str]:
    return {x for x in re.findall(r"[a-z0-9]+", s.lower()) if x not in STOPWORDS}


def token_proxy(s: str) -> int:
    """NOT a model tokenizer. Offline comparison-only word/punctuation proxy."""
    return len(re.findall(r"\w+|[^\w\s]", s, flags=re.UNICODE))


@dataclass(frozen=True)
class Task:
    id: str
    question: str
    expected: str


@dataclass
class Trace:
    task_id: str
    mode: str
    success: bool
    response: str
    files_read: list[str]
    input_token_proxy: int
    output_token_proxy: int
    elapsed_ms: float
    billed_usd: None = None


class Environment:
    def __init__(self, corpus: Path, index: Path | None = None):
        self.corpus = corpus
        self.index = index
        self.docs = sorted(corpus.glob("*.md"))
        if not self.docs:
            raise ValueError(f"Empty environment: {corpus}")

    def select(self, question: str) -> tuple[list[Path], str]:
        if not self.index:
            return self.docs, ""
        entries = json.loads(self.index.read_text(encoding="utf-8"))["entries"]
        q = tokens(question)
        scored = [(len(q & set(entry["keywords"])), entry["filename"]) for entry in entries]
        best = max((score for score, _ in scored), default=0)
        if best == 0:
            return self.docs, "fallback: no index match"
        matches = [self.corpus / filename for score, filename in scored if score == best]
        return sorted(matches), f"index candidates: {', '.join(p.name for p in matches)}"


def read_topic_answer(doc: Path) -> tuple[str, str]:
    text = doc.read_text(encoding="utf-8")
    topic = re.search(r"^topic:\s*(.*)$", text, flags=re.MULTILINE)
    answer = re.search(r"^answer:\s*(.*)$", text, flags=re.MULTILINE)
    if not topic or not answer:
        raise ValueError(f"Missing topic/answer in {doc}")
    return topic.group(1), answer.group(1)


def run_task(task: Task, environment: Environment, mode: str) -> Trace:
    start = time.perf_counter()
    selected, routing_observation = environment.select(task.question)
    # Only selected documents enter the mock agent's context.
    observations = [(p, p.read_text(encoding="utf-8")) for p in selected]
    ranked: list[tuple[int, str]] = []
    for p, _ in observations:
        topic, answer = read_topic_answer(p)
        ranked.append((len(tokens(task.question) & tokens(topic)), answer))
    max_score = max((score for score, _ in ranked), default=0)
    response = next((answer for score, answer in ranked if score == max_score), "") if max_score else ""
    consumed = task.question + "\n" + routing_observation + "\n" + "\n".join(s for _, s in observations)
    return Trace(
        task_id=task.id,
        mode=mode,
        success=response.strip().casefold() == task.expected.strip().casefold(),
        response=response,
        files_read=[p.name for p, _ in observations],
        input_token_proxy=token_proxy(consumed),
        output_token_proxy=token_proxy(response),
        elapsed_ms=round((time.perf_counter() - start) * 1000, 4),
    )


def build_index(corpus: Path, output: Path) -> dict:
    """Deterministic metadata-based navigation index, not an LLM optimizer.

    Index stores only a filename and topic keywords; it cannot access task answers.
    """
    entries = []
    for path in sorted(corpus.glob("*.md")):
        text = path.read_text(encoding="utf-8")
        topic = re.search(r"^topic:\s*(.*)$", text, flags=re.MULTILINE)
        if not topic:
            raise ValueError(f"Missing topic in {path}")
        entries.append({"filename": path.name, "keywords": sorted(tokens(topic.group(1)))})
    payload = {"method": "toy_topic_index", "entries": entries}
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    return payload


def load_tasks(path: Path) -> list[Task]:
    return [Task(**entry) for entry in json.loads(path.read_text(encoding="utf-8"))]


def save_traces(path: Path, traces: list[Trace]):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps(asdict(x)) + "\n" for x in traces), encoding="utf-8")


def summarize(traces: list[Trace]) -> dict:
    return {
        "tasks": len(traces),
        "successes": sum(t.success for t in traces),
        "input_token_proxy": sum(t.input_token_proxy for t in traces),
        "output_token_proxy": sum(t.output_token_proxy for t in traces),
        "files_read": sum(len(t.files_read) for t in traces),
        "billed_usd": None,
    }


def demo(root: Path, output: Path) -> dict:
    corpus = root / "fixtures" / "corpus"
    tasks = load_tasks(root / "fixtures" / "tasks.json")
    baseline_env = Environment(corpus)
    baseline = [run_task(t, baseline_env, "baseline") for t in tasks]
    index_file = output / "topic_index.json"
    index = build_index(corpus, index_file)
    candidate_env = Environment(corpus, index_file)
    candidate = [run_task(t, candidate_env, "topic_index") for t in tasks]
    baseline_summary, optimized_summary = summarize(baseline), summarize(candidate)
    original = baseline_summary["input_token_proxy"]
    reduction = 1 - optimized_summary["input_token_proxy"] / original if original else None
    result = {
        "measurement_type": "offline_mock_not_real_api",
        "scientific_status": "pipeline_smoke_test_not_envopt_replication",
        "note": "Proxy token reductions are not USD savings, net cost savings, or real model metrics.",
        "index_build_files": len(index["entries"]),
        "index_cost_usd": None,
        "net_cost_savings": None,
        "baseline": baseline_summary,
        "optimized": optimized_summary,
        "proxy_input_token_reduction": reduction,
        "all_tasks_pass_both": all(x.success for x in baseline + candidate),
    }
    output.mkdir(parents=True, exist_ok=True)
    save_traces(output / "baseline.jsonl", baseline)
    save_traces(output / "optimized.jsonl", candidate)
    (output / "comparison.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    (output / "comparison.md").write_text(
        "# Offline mock comparison\n\n"
        "**Not an EnvOpt replication and not real API cost savings.**\n\n"
        f"Baseline success: {baseline_summary['successes']}/{baseline_summary['tasks']}\n\n"
        f"Candidate success: {optimized_summary['successes']}/{optimized_summary['tasks']}\n\n"
        f"Baseline proxy input tokens: {original}\n\n"
        f"Candidate proxy input tokens: {optimized_summary['input_token_proxy']}\n\n"
        f"Proxy reduction: {100*reduction:.1f}%\n\n" if reduction is not None else "Proxy reduction: unavailable\n",
        encoding="utf-8",
    )
    return result
