"""Deterministic integration example for the general-purpose runtime."""

from dataclasses import replace
from decimal import Decimal
from pathlib import Path
from tempfile import TemporaryDirectory

from .runtime import Aurolio
from .types import AgentRequest, ContextBlock, Measurement, Outcome, Strategy, Tool

_WORKLOADS = {
    "coding": "route_index",
    "research": "source_catalog",
    "support": "product_manual",
}



def _run_workload(runtime: Aurolio, workload: str, expected: str) -> list[str]:
    request = AgentRequest(
        "Return the canonical source name.", "offline-demo", workload, "fixture-v1",
        "fixture-default",
        context=(ContextBlock("Use the canonical source.", pinned=True),
                 ContextBlock(expected), ContextBlock(expected)),
        tools=(Tool("find", "{}"), Tool("find", "{}")),
        allowed_models=("fixture-alternate",),
        navigation_hint=f"Open {expected}.",
        environment_hint="Use the fixture's read-only mode.",
        cache_namespace="offline-demo",
    )
    baseline = Measurement(True, Decimal(1))
    treatment = Measurement(True, Decimal(".7"), overhead_usd=Decimal(".01"))
    runtime.remember(request, f"The canonical source was {expected}.", baseline)

    def adapter(adapted: AgentRequest) -> Outcome[str]:
        answer = adapted.context[1].text
        changed = adapted != request
        return Outcome(answer, replace(treatment if changed else baseline,
                                       success=answer == expected))

    selected = []
    for strategy in Strategy:
        alternate = "fixture-alternate" if strategy is Strategy.MODEL else None
        for index in range(5):
            runtime.evaluate_pair(
                request, strategy, f"fixture-{index}", adapter, target_model=alternate,
                treatment_first=index % 2 == 0,
            )
        result = runtime.run(request, adapter, strategies=(strategy,))
        if result.strategy is not None and result.outcome.measurement.success:
            selected.append(result.strategy.value)
    return selected


def run_demo() -> dict:
    """Exercise every intervention using disposable, explicitly synthetic evidence."""
    with TemporaryDirectory(prefix="aurolio-demo-") as directory:
        runtime = Aurolio(Path(directory) / "synthetic.sqlite")
        examples = [
            {"workload": workload, "verified_fixture_strategies": _run_workload(runtime, workload, expected)}
            for workload, expected in _WORKLOADS.items()
        ]
    return {"data_origin": "synthetic_fixture", "examples": examples}
