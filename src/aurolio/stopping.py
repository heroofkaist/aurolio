"""Early stopping for agent attempts that are unlikely to succeed (Stage 11B).

An attempt that keeps running after it has stopped making progress still costs
tokens and time, and every one of those costs lands in the numerator of cost per
successful task. ``AttemptMonitor`` ends an attempt when one of three
pre-registered signals appears:

* ``no_edit``: the agent has spent ``max_turns_without_edit`` turns without a
  successful edit;
* ``failed_verification``: verification (for example the test suite) has failed
  ``max_failed_verifications`` times after an edit;
* ``generation_aborted``: the model runtime aborted a generation (for example a
  token-repetition loop).

In every successful coding attempt recorded in Aurolio's evidence bundles up to
Stage 11B, the first edit came within four turns and the first test run after it
passed. The default limits are set from those records. Stopping never changes
grading: the caller still grades whatever state the attempt left behind.
"""

from __future__ import annotations

from dataclasses import dataclass

STOP_POLICY_VERSION = "stage11b-early-stop-v1"
STOP_POLICY_V2_VERSION = "stage11e-early-stop-v2"


@dataclass(frozen=True)
class StopPolicy:
    max_turns_without_edit: int | None = 5
    max_failed_verifications: int | None = 1
    stop_on_generation_abort: bool = True
    version: str = STOP_POLICY_VERSION
    # v2: a rejected edit also counts as progress for the no-edit rule.
    count_edit_attempts: bool = False

    def describe(self) -> str:
        extra = ",count_edit_attempts=True" if self.count_edit_attempts else ""
        return (
            f"{self.version}(max_turns_without_edit={self.max_turns_without_edit},"
            f"max_failed_verifications={self.max_failed_verifications},"
            f"stop_on_generation_abort={self.stop_on_generation_abort}{extra})"
        )

    def __post_init__(self) -> None:
        for name in ("max_turns_without_edit", "max_failed_verifications"):
            value = getattr(self, name)
            if value is not None and (type(value) is not int or value < 1):
                raise ValueError(f"{name} must be None or a positive integer")


def stop_policy_v2() -> StopPolicy:
    """Stage 11E rules: allow a second patch after a failed test run, and treat a rejected edit as
    progress. Stage 11D showed the v1 rules cut off repairs that came after a failed first patch."""
    return StopPolicy(max_failed_verifications=2, count_edit_attempts=True, version=STOP_POLICY_V2_VERSION)


class AttemptMonitor:
    """Track one attempt and report when it should stop."""

    def __init__(self, policy: StopPolicy | None = None) -> None:
        self.policy = policy or StopPolicy()
        self.turns = 0
        self.edits = 0
        self.edit_attempts = 0
        self.failed_verifications = 0
        self.stop_reason: str | None = None

    def observe_tool(
        self, *, edited: bool = False, verification_failed: bool = False, edit_attempted: bool = False,
    ) -> None:
        """Record the outcome of one tool call in the current turn."""
        if edited:
            self.edits += 1
        if edited or edit_attempted:
            self.edit_attempts += 1
        if verification_failed and self.edits > 0:
            self.failed_verifications += 1

    def observe_generation_abort(self) -> str | None:
        if self.policy.stop_on_generation_abort:
            self.stop_reason = "early_stop_generation_aborted"
        return self.stop_reason

    def end_turn(self) -> str | None:
        """Call once after each model turn. Returns a stop reason, or None to continue."""
        self.turns += 1
        limit = self.policy.max_failed_verifications
        if limit is not None and self.failed_verifications >= limit:
            self.stop_reason = "early_stop_failed_verification"
        limit = self.policy.max_turns_without_edit
        progress = self.edit_attempts if self.policy.count_edit_attempts else self.edits
        if self.stop_reason is None and limit is not None and progress == 0 and self.turns >= limit:
            self.stop_reason = "early_stop_no_edit"
        return self.stop_reason
