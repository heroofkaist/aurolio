"""Deterministic, offline environment optimization primitives and adaptive gate."""
from .ablation import AblationComparisonResult, PolicyArmSummary, run_policy_ablation
from .gate import (
    BreakEvenAnalysis,
    GateDecision,
    GateDecisionType,
    GateFeatures,
    GateReasonCode,
    OptimizationBudgetPolicy,
    OptimizationGate,
    PreExecutionFeatures,
    ReuseScenarioAnalysis,
    TraceFeatures,
    build_gate_features,
    evaluate_break_even,
    extract_pre_execution_features,
    extract_trace_features,
)

__all__ = [
    "AblationComparisonResult",
    "BreakEvenAnalysis",
    "GateDecision",
    "GateDecisionType",
    "GateFeatures",
    "GateReasonCode",
    "OptimizationBudgetPolicy",
    "OptimizationGate",
    "PolicyArmSummary",
    "PreExecutionFeatures",
    "ReuseScenarioAnalysis",
    "TraceFeatures",
    "build_gate_features",
    "evaluate_break_even",
    "extract_pre_execution_features",
    "extract_trace_features",
    "run_policy_ablation",
]
