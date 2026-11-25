"""Small supervised controller for the offline context-selection pilot."""

from dataclasses import dataclass
from math import exp, isfinite

FEATURES = ("named_records", "top_score_gap", "query_length", "relationship_terms")


@dataclass(frozen=True)
class ContextPolicy:
    bias: float
    weights: tuple[float, ...]
    threshold: float = 0.65

    def probability(self, signals: tuple[float, ...]) -> float:
        if len(signals) != len(self.weights) or not all(map(isfinite, signals)):
            raise ValueError("Invalid policy features")
        logit = self.bias + sum(weight * feature for weight, feature in zip(self.weights, signals))
        return 1 / (1 + exp(max(-60.0, min(60.0, -logit))))

    def use_compact(self, signals: tuple[float, ...]) -> bool:
        return self.probability(signals) >= self.threshold


def fit_policy(examples: list[tuple[tuple[float, ...], bool]]) -> ContextPolicy:
    """Fit deterministic L2-regularized logistic regression by batch gradient descent."""
    if not examples:
        raise ValueError("At least one complete supervised example is required")
    bias = 0.0
    weights = [0.0] * len(FEATURES)
    for _ in range(400):
        model = ContextPolicy(bias, tuple(weights))
        errors = [(signals, model.probability(signals) - label) for signals, label in examples]
        bias -= 0.15 * sum(error for _, error in errors) / len(errors)
        for index, weight in enumerate(weights):
            gradient = sum(signals[index] * error for signals, error in errors) / len(errors)
            weights[index] -= 0.15 * (gradient + 0.02 * weight)
    return ContextPolicy(bias, tuple(weights))
