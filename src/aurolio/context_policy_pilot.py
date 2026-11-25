"""Paired, loopback-only development evaluation using generated retrieval cases."""

import argparse
import hashlib
import http.client
import json
import random
import re
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from statistics import median

from .context_policy import FEATURES, ContextPolicy, fit_policy

MODELS = ("qwen2.5-coder:7b", "qwen3:4b")
SEEDS = {"train": 216, "validation": 802, "diagnostic": 1947}
SIZES = {"train": 10, "validation": 6, "diagnostic": 6}
WORKLOADS = {"code": "build record", "research": "study record", "support": "policy record"}
MODEL_OPTIONS = {"seed": 42, "temperature": 0, "num_ctx": 2048, "num_predict": 48}
RELATIONSHIP_TERMS = {"redirects", "redirect", "linked", "related", "follow", "target", "pointer"}
RATE_USD_PER_HOUR = 2.0
BUDGET_SECONDS = 600
REQUEST_SECONDS = 30
ARMS = ("full", "compact")
_ANSWER_FORMAT = {
    "type": "object",
    "properties": {
        "answer": {"type": "string",
                   "pattern": "^(?:[A-Z][0-9A-F]{8}(?:,[A-Z][0-9A-F]{8}){0,2}|UNKNOWN)$"},
    },
    "required": ["answer"],
    "additionalProperties": False,
}


@dataclass(frozen=True)
class Case:
    task_id: str
    workload: str
    query: str
    records: tuple[tuple[str, str], ...]
    answer: str


def build_cases(split: str) -> list[Case]:
    rng = random.Random(SEEDS[split])
    cases = []
    for workload, title in WORKLOADS.items():
        for index in range(SIZES[split]):
            case_id = f"{split}-{workload}-{index:02}"
            labels = [f"REF{value}" for value in rng.sample(range(100, 999), 12)]
            prefix = {"train": "D", "validation": "V", "diagnostic": "C"}[split]
            values = [prefix + hashlib.sha256(f"{case_id}/{i}".encode()).hexdigest()[:8].upper()
                      for i in range(len(labels))]
            links = [rng.choice([j for j in range(len(labels)) if j != i])
                     for i in range(len(labels))]
            records = tuple(
                (label, (
                    f"{title.title()} {label}. Verification code: {value}. "
                    f"This record redirects to {labels[links[i]]} when a linked code is requested. "
                    "This entry was archived with routine review notes, standard access and "
                    "normal retention. Verification codes belong to individual entries. "
                    "Lookup results should be recorded in the order requested. "
                    "This entry has completed the routine documentation check."
                ))
                for i, (label, value) in enumerate(zip(labels, values))
            )
            selected = rng.sample(range(len(records)), 3)
            first, second, third = selected
            if index % 3 == 0:
                query = f"Give the verification code of {labels[first]}."
                answer = values[first]
            elif index % 3 == 1:
                query = (
                    f"Give the verification codes of {labels[first]}, {labels[second]} and "
                    f"{labels[third]}, in that order, separated by commas."
                )
                answer = ",".join(values[i] for i in selected)
            else:
                query = (
                    f"Follow the redirect from {labels[first]} and give the linked record's "
                    "verification code."
                )
                answer = values[links[first]]
            cases.append(Case(case_id, workload, query, records, answer))
    rng.shuffle(cases)
    return cases


def _rank(case: Case) -> list[tuple[str, str]]:
    named = set(re.findall(r"\bREF\d{3}\b", case.query))
    return sorted(case.records, key=lambda record: record[0] not in named)


def views(case: Case) -> dict[str, str]:
    return {arm: _context(case, arm) for arm in ARMS}


def _context(case: Case, arm: str) -> str:
    records = case.records if arm == "full" else _rank(case)[:2]
    return "\n".join(record for _, record in records)


def features(case: Case) -> tuple[float, ...]:
    names = len(set(re.findall(r"\bREF\d{3}\b", case.query)))
    words = re.findall(r"[a-z]+", case.query.lower())
    first_two = _rank(case)[:2]
    gap = float(first_two[0][0] in case.query) - float(first_two[1][0] in case.query)
    return (names / 3, gap, len(words) / 20, float(bool(set(words) & RELATIONSHIP_TERMS)))


def _call(path: str, deadline: float, payload: dict | None = None) -> dict:
    remaining = deadline - time.monotonic()
    if remaining <= 0:
        raise TimeoutError("Pilot ran out of wall-clock budget")
    connection = http.client.HTTPConnection("127.0.0.1", 11434, timeout=min(remaining, REQUEST_SECONDS))
    try:
        if payload is None:
            connection.request("GET", path)
        else:
            connection.request("POST", path, json.dumps(payload), {"Content-Type": "application/json"})
        response = connection.getresponse()
        if response.status != 200:
            raise RuntimeError(f"Ollama returned HTTP {response.status}")
        return json.loads(response.read())
    finally:
        connection.close()


def _attempt(case: Case, arm: str, model: str, deadline: float, *, structured: bool = False) -> dict:
    start = time.perf_counter()
    context = _context(case, arm)
    system = (
        "Use only the supplied records. Return the requested verification code or comma-separated "
        "codes, with no commentary. If necessary information is missing, return UNKNOWN."
    )
    payload = {
        "model": model,
        "messages": [
            {"role": "system", "content": system},
            {"role": "user", "content": f"{context}\n\n{case.query}"},
        ],
        "think": False, "stream": False, "options": MODEL_OPTIONS,
    }
    if structured:
        payload["format"] = _ANSWER_FORMAT
    result = _call("/api/chat", deadline, payload)
    elapsed_ms = (time.perf_counter() - start) * 1000
    incoming = result.get("prompt_eval_count")
    outgoing = result.get("eval_count")
    if type(incoming) is not int or type(outgoing) is not int or incoming <= 0 or outgoing <= 0:
        raise ValueError("Ollama returned incomplete usage")
    reply = result["message"]["content"]
    if structured:
        try:
            parsed = json.loads(reply)
            reply = parsed.get("answer") if isinstance(parsed, dict) else None
        except json.JSONDecodeError:
            reply = None
    answer = ",".join(part.strip() for part in reply.strip().split(",")) if isinstance(reply, str) else ""
    return {
        "success": answer == case.answer,
        "input_tokens": incoming,
        "output_tokens": outgoing,
        "elapsed_ms": elapsed_ms,
        "model_duration_ns": result.get("total_duration"),
        "done_reason": result.get("done_reason"),
    }


def _collect(
    cases: list[Case], model: str, split: str, output: Path, deadline: float,
    policy: ContextPolicy | None = None,
    *, structured: bool = False,
) -> list[dict]:
    rows = []
    with output.open("x", encoding="utf-8") as stream:
        for index, case in enumerate(cases):
            started = time.perf_counter()
            signals = features(case)
            if policy is not None:
                chosen = "compact" if policy.use_compact(signals) else "full"
            else:
                chosen = None
            gate_ms = (time.perf_counter() - started) * 1000 if policy is not None else 0
            # Alternating randomized case order balances first-arm cache/latency effects.
            order = ARMS if index % 2 == 0 else tuple(reversed(ARMS))
            paired = {"id": case.task_id, "workload": case.workload, "split": split,
                      "model": model, "features": signals, "chosen": chosen, "order": order,
                      "gate_ms": gate_ms, "arms": {}}
            for arm in order:
                try:
                    measured = _attempt(case, arm, model, deadline, structured=structured)
                except (OSError, RuntimeError, ValueError, KeyError) as error:
                    paired["arms"][arm] = {"error": type(error).__name__}
                    stream.write(json.dumps(paired) + "\n")
                    stream.flush()
                    raise
                paired["arms"][arm] = measured
            stream.write(json.dumps(paired) + "\n")
            stream.flush()
            rows.append(paired)
    return rows


def _scores(rows: list[dict], training_ms: float, acquisition_ms: float) -> dict:
    summary = {}
    for strategy in ("full", "compact", "heuristic", "learned"):
        observations = []
        for row in rows:
            if strategy == "learned":
                arm = row["chosen"]
            elif strategy == "heuristic":
                arm = "compact" if row["features"][0] == 1 / 3 and not row["features"][3] else "full"
            else:
                arm = strategy
            observations.append((arm, row["arms"][arm], row["gate_ms"] if strategy == "learned" else 0))
        successes = sum(arm["success"] for _, arm, _ in observations)
        elapsed = [arm["elapsed_ms"] + gate for _, arm, gate in observations]
        cost = sum(elapsed) / 3_600_000 * RATE_USD_PER_HOUR
        baseline_regressions = sum(
            row["arms"]["full"]["success"] and not arm["success"]
            for row, (_, arm, _) in zip(rows, observations)
        )
        summary[strategy] = {
            "attempts": len(rows), "passes": successes, "baseline_regressions": baseline_regressions,
            "input_tokens": sum(arm["input_tokens"] for _, arm, _ in observations),
            "output_tokens": sum(arm["output_tokens"] for _, arm, _ in observations),
            "compact_selections": sum(name == "compact" for name, _, _ in observations),
            "median_ms": median(elapsed),
            "estimated_cost_per_success_usd": cost / successes if successes else None,
            "estimated_cost_per_success_usd_with_fit": (
                (cost + training_ms / 3_600_000 * RATE_USD_PER_HOUR) / successes
                if strategy == "learned" and successes else None
            ),
            "estimated_cost_per_success_usd_with_all_training": (
                (cost + (training_ms + acquisition_ms) / 3_600_000 * RATE_USD_PER_HOUR) / successes
                if strategy == "learned" and successes else None
            ),
        }
    return summary


def _warm_model(model: str, deadline: float) -> float:
    start = time.perf_counter()
    _call("/api/chat", deadline, {
        "model": model, "stream": False, "think": False,
        "messages": [{"role": "user", "content": "Reply with the single letter A."}],
        "options": {**MODEL_OPTIONS, "num_predict": 8},
    })
    return (time.perf_counter() - start) * 1000


def run(output: Path) -> dict:
    deadline = time.monotonic() + BUDGET_SECONDS
    version = _call("/api/version", deadline)["version"]
    available = {item["name"]: item["digest"] for item in _call("/api/tags", deadline)["models"]}
    model_ids = {model: available[model] for model in MODELS}
    output.mkdir(parents=True, exist_ok=False)
    training, validation = build_cases("train"), build_cases("validation")
    manifest = {
        "status": "started", "fixture_origin": "generated", "execution_origin": "observed_local",
        "ollama_version": version,
        "model_digests": model_ids, "model_options": MODEL_OPTIONS,
        "fixture_hashes": {split: hashlib.sha256(json.dumps(
            [asdict(case) for case in cases], sort_keys=True,
        ).encode()).hexdigest() for split, cases in (("train", training), ("validation", validation))},
        "decision_rule": {"threshold": 0.65, "min_cost_reduction": 0.20, "allowed_pair_regressions": 0},
    }
    (output / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    warmup_ms = {MODELS[0]: _warm_model(MODELS[0], deadline)}
    logged = _collect(training, MODELS[0], "train", output / "train.jsonl", deadline)
    acquisition_ms = warmup_ms[MODELS[0]] + sum(
        arm["elapsed_ms"] for row in logged for arm in row["arms"].values()
    )
    start = time.perf_counter()
    policy = fit_policy([
        (row["features"], row["arms"]["compact"]["success"] and
         row["arms"]["compact"]["input_tokens"] < row["arms"]["full"]["input_tokens"])
        for row in logged
    ])
    training_ms = (time.perf_counter() - start) * 1000
    snapshot = {"features": FEATURES, **asdict(policy), "fit_ms": training_ms}
    policy_path = output / "policy.json"
    policy_path.write_text(json.dumps(snapshot, indent=2) + "\n")
    fit_sha256 = hashlib.sha256(policy_path.read_bytes()).hexdigest()
    report = {}
    for index, model in enumerate(MODELS):
        if model not in warmup_ms:
            warmup_ms[model] = _warm_model(model, deadline)
        logged = _collect(validation, model, "validation", output / f"validation-{index}.jsonl",
                          deadline, policy)
        report[model] = _scores(logged, training_ms, acquisition_ms)
    end_tags = {item["name"]: item["digest"] for item in _call("/api/tags", deadline)["models"]}
    if any(end_tags.get(model) != digest for model, digest in model_ids.items()):
        raise RuntimeError("Model digest changed during benchmark")
    summary = {**manifest, "status": "complete", "policy_sha256": fit_sha256,
               "estimated_hourly_rate_usd": RATE_USD_PER_HOUR, "comparisons": report,
               "acquisition_ms": acquisition_ms, "fit_ms": training_ms, "warmup_ms": warmup_ms}
    (output / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    return summary


def run_diagnostic(output: Path, frozen_run: Path) -> dict:
    """Check output constraints on a fresh cohort without retraining the controller."""
    deadline = time.monotonic() + 300
    original = json.loads((frozen_run / "summary.json").read_text())
    checkpoint = (frozen_run / "policy.json").read_bytes()
    digest = hashlib.sha256(checkpoint).hexdigest()
    if digest != original["policy_sha256"]:
        raise ValueError("Frozen policy digest mismatch")
    saved = json.loads(checkpoint)
    if tuple(saved["features"]) != FEATURES:
        raise ValueError("Frozen policy feature order changed")
    policy = ContextPolicy(saved["bias"], tuple(saved["weights"]), saved["threshold"])
    model = MODELS[1]
    tags = {item["name"]: item["digest"] for item in _call("/api/tags", deadline)["models"]}
    if tags.get(model) != original["model_digests"].get(model):
        raise ValueError("Diagnostic requires the same Qwen3 model digest")
    cases = build_cases("diagnostic")
    output.mkdir(parents=True, exist_ok=False)
    manifest = {
        "status": "started", "model": model, "model_digest": tags[model],
        "policy_sha256": digest, "options": MODEL_OPTIONS, "structured_format": _ANSWER_FORMAT,
        "fixture_hash": hashlib.sha256(json.dumps(
            [asdict(case) for case in cases], sort_keys=True,
        ).encode()).hexdigest(),
    }
    (output / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    _warm_model(model, deadline)
    results = {}
    for structured in (False, True):
        mode = "structured" if structured else "unconstrained"
        rows = _collect(cases, model, "diagnostic", output / f"{mode}.jsonl", deadline, policy,
                        structured=structured)
        results[mode] = {
            "length_stops": sum(arm["done_reason"] == "length"
                                for row in rows for arm in row["arms"].values()),
            "comparisons": _scores(rows, original["fit_ms"], original["acquisition_ms"]),
        }
    end_tags = {item["name"]: item["digest"] for item in _call("/api/tags", deadline)["models"]}
    if end_tags.get(model) != tags[model]:
        raise RuntimeError("Model digest changed during diagnostic")
    summary = {**manifest, "status": "complete", "results": results}
    (output / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--diagnose-qwen3-from", type=Path, metavar="FROZEN_RUN")
    args = parser.parse_args()
    result = (run_diagnostic(args.output, args.diagnose_qwen3_from)
              if args.diagnose_qwen3_from else run(args.output))
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
