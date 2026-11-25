import tempfile
import unittest
from dataclasses import replace
from decimal import Decimal
from pathlib import Path

from aurolio import AgentRequest, Aurolio, ContextBlock, Measurement, Outcome, Pair, Strategy, Tool


def measurement(ok=True, cost="1", overhead="0"):
    return Measurement(ok, Decimal(cost), overhead_usd=Decimal(overhead), tokens=20)


class RuntimeTests(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.runtime = Aurolio(Path(directory.name) / "metrics.sqlite")
        self.request = AgentRequest(
            task="private question", workspace="workspace", workload="support",
            revision="adapter-and-grader-v1", model="large", allowed_models=("small",),
            context=(ContextBlock("prefix", True), ContextBlock("duplicate"),
                     ContextBlock("duplicate"), ContextBlock("prefix", True)),
            tools=(Tool("search", '{"type": "object"}'), Tool("search", '{"type": "object"}')),
            navigation_hint="Read the index", environment_hint="Use the read-only search mode",
            cache_namespace="provider-cache",
        )

    def qualify(self, strategy, baseline=None, treatment=None, *, target=None):
        for i in range(5):
            self.runtime.record_pair(
                self.request, strategy, Pair(
                    str(i), baseline or measurement(), treatment or measurement(cost=".69", overhead=".01"),
                ), target_model=target,
            )

    def test_no_evidence_preserves_request(self):
        result = self.runtime.run(self.request, lambda req: Outcome(req, measurement()))
        self.assertIs(result.outcome.value, self.request)
        self.assertEqual(result.strategy, None)

    def test_each_strategy_changes_only_the_adapter_input(self):
        expected = {
            Strategy.CONTEXT: ("context", (self.request.context[0], self.request.context[1],
                                           self.request.context[3])),
            Strategy.TOOLS: ("tools", (self.request.tools[0],)),
            Strategy.NAVIGATION: ("context", (*self.request.context,
                                              ContextBlock("Read the index"))),
            Strategy.ENVIRONMENT: ("context", (*self.request.context,
                                               ContextBlock("Use the read-only search mode"))),
            Strategy.EXPERIENCE: ("context", (*self.request.context,
                                              ContextBlock("Try the verified recovery steps."))),
            Strategy.CACHE: ("cache_key", self.request.cache_namespace + ":"),
            Strategy.MODEL: ("model", "small"),
        }
        self.runtime.remember(self.request, "Try the verified recovery steps.", measurement())
        for strategy, (field, value) in expected.items():
            with self.subTest(strategy=strategy):
                self.qualify(strategy, target="small" if strategy is Strategy.MODEL else None)
                result = self.runtime.run(
                    self.request, lambda req: Outcome(req, measurement(cost=".70")),
                    strategies=(strategy,),
                )
                self.assertEqual(result.strategy, strategy)
                output = result.outcome.value
                if strategy is Strategy.CACHE:
                    self.assertTrue(output.cache_key.startswith(value))
                    self.assertEqual(output, replace(self.request, cache_key=output.cache_key))
                else:
                    self.assertEqual(output, replace(self.request, **{field: value}))

    def test_quality_overhead_and_scope_fail_closed(self):
        self.qualify(Strategy.CONTEXT, treatment=measurement(ok=False, cost=".1"))
        self.qualify(Strategy.TOOLS, treatment=measurement(cost=".4", overhead=".1"))
        self.qualify(Strategy.MODEL, target="small")
        for request in (replace(self.request, allowed_models=()),
                        replace(self.request, revision="revised-evaluator"),
                        replace(self.request, workload="research"),
                        replace(self.request, workspace="other")):
            self.assertIsNone(self.runtime.run(request, lambda req: Outcome(req, measurement())).strategy)

    def test_pair_identity_and_baseline_mismatches_rejected(self):
        self.qualify(Strategy.CONTEXT)
        pair = Pair("0", measurement(), measurement(cost=".3"))
        with self.assertRaisesRegex(ValueError, "already exists"):
            self.runtime.record_pair(self.request, Strategy.CONTEXT, pair)
        with self.assertRaisesRegex(ValueError, "baseline"):
            self.runtime.record_pair(
                self.request, Strategy.TOOLS, Pair("0", measurement(cost="2"), measurement()),
            )

    def test_failure_quarantines_and_replay_must_be_explicit(self):
        self.qualify(Strategy.CONTEXT)
        inputs = []

        def adapter(request):
            inputs.append(request)
            return Outcome("output", measurement(ok=len(inputs) > 1, cost=".4"))

        result = self.runtime.run(self.request, adapter, replay_safe=True)
        self.assertEqual(inputs[-1], self.request)
        self.assertTrue(result.rolled_back)
        self.assertEqual(result.total_cost_usd, Decimal(".8"))
        self.assertTrue(result.outcome.measurement.success)
        runtime = Aurolio(self.runtime.path)
        inputs.clear()
        self.assertIsNone(runtime.run(self.request, adapter).strategy)
        self.assertEqual(len(inputs), 1)

    def test_failed_optimized_request_is_not_replayed_by_default(self):
        self.qualify(Strategy.CONTEXT)
        result = self.runtime.run(self.request, lambda req: Outcome(req, measurement(ok=False)))
        self.assertFalse(result.rolled_back)
        self.assertEqual(result.total_cost_usd, Decimal(1))

    def test_unverified_experience_is_rejected_and_scoped(self):
        with self.assertRaises(ValueError):
            self.runtime.remember(self.request, "Keep private", measurement(ok=False))
        self.runtime.remember(replace(self.request, workspace="another"), "Keep private", measurement())
        result = self.runtime.run(self.request, lambda req: Outcome(req, measurement()))
        self.assertEqual(result.outcome.value.context, self.request.context)

    def test_bad_numeric_values_refused(self):
        for cost in ("NaN", "Infinity", "-1"):
            with self.subTest(cost=cost), self.assertRaises(ValueError):
                measurement(cost=cost)
        with self.assertRaises(ValueError):
            measurement(cost=".1", overhead=".2")

    def test_usage_containing_prompt_is_never_written(self):
        self.runtime.run(self.request, lambda req: Outcome("private answer", measurement()))
        data = self.runtime.path.read_bytes()
        self.assertNotIn(b"private", data)
        self.assertEqual(Decimal(self.runtime.activity()[0]["cost_usd"]), Decimal(1))

    def test_replaced_experience_requires_fresh_evidence(self):
        self.runtime.remember(self.request, "Old approved note", measurement())
        self.qualify(Strategy.EXPERIENCE)
        self.runtime.remember(self.request, "New approved note", measurement())
        run = self.runtime.run(self.request, lambda req: Outcome(req, measurement()))
        self.assertIsNone(run.strategy)

    def test_gate_overhead_adds_to_reported_cost_when_priced(self):
        priced = Aurolio(self.runtime.path, gate_cost_per_second_usd=Decimal(1))
        result = priced.run(self.request, lambda req: Outcome(req, measurement()))
        self.assertGreater(result.total_cost_usd, 1)
        self.assertEqual(
            Decimal(priced.activity()[0]["overhead_usd"]), result.total_cost_usd - 1,
        )

    def test_controlled_evaluation_builds_and_records_the_actual_candidate(self):
        for i in range(5):
            pair = self.runtime.evaluate_pair(
                self.request, Strategy.CONTEXT, str(i),
                lambda req: Outcome(
                    req, measurement(cost="1" if req == self.request else ".70"),
                ),
            )
            self.assertEqual(pair.baseline.cost_usd, 1)
            self.assertEqual(pair.treatment.cost_usd, Decimal(".7"))
        run = self.runtime.run(self.request, lambda req: Outcome(req, measurement()))
        self.assertEqual(run.strategy, Strategy.CONTEXT)

    def test_controlled_evaluation_refuses_noop_without_running_adapter(self):
        with self.assertRaisesRegex(ValueError, "does not change"):
            self.runtime.evaluate_pair(
                replace(self.request, navigation_hint=""), Strategy.NAVIGATION, "test",
                lambda req: self.fail("no-op must not execute"),
            )

    def test_evaluation_reuses_stored_baseline(self):
        calls = []

        def adapter(request):
            calls.append(request)
            return Outcome(None, measurement(cost="1" if len(calls) == 1 else ".7"))

        self.runtime.evaluate_pair(self.request, Strategy.CONTEXT, "shared", adapter)
        second = self.runtime.evaluate_pair(self.request, Strategy.TOOLS, "shared", adapter)
        self.assertEqual(len(calls), 3)
        self.assertEqual(second.baseline, measurement())

    def test_noop_import_cannot_qualify_later_changes(self):
        request = replace(self.request, cache_namespace="")
        with self.assertRaisesRegex(ValueError, "does not change"):
            self.runtime.record_pair(
                request, Strategy.CACHE, Pair("noop", measurement(), measurement(cost=".7")),
            )

    def test_unprofitable_gate_cost_blocks_optimization(self):
        from unittest.mock import patch

        self.qualify(Strategy.CONTEXT)
        priced = Aurolio(self.runtime.path, gate_cost_per_second_usd=Decimal(10))
        with patch("aurolio.runtime.perf_counter", side_effect=(0, .1, .11, .12)):
            result = priced.run(self.request, lambda req: Outcome(req, measurement()))
        self.assertIsNone(result.strategy)
        self.assertIs(result.outcome.value, self.request)

    def test_exception_during_rollback_retains_known_spend_and_quarantines(self):
        self.qualify(Strategy.CONTEXT)

        def adapter(request):
            if request == self.request:
                raise RuntimeError("private adapter error")
            return Outcome(None, measurement(ok=False, cost=".4"))

        with self.assertRaisesRegex(RuntimeError, "private adapter error"):
            self.runtime.run(self.request, adapter, replay_safe=True)
        row = self.runtime.activity()[0]
        self.assertFalse(row["cost_complete"])
        self.assertTrue(row["rolled_back"])
        self.assertEqual(Decimal(row["cost_usd"]), Decimal(".4"))
        self.assertNotIn(b"private adapter error", self.runtime.path.read_bytes())
        result = self.runtime.run(self.request, lambda req: Outcome(req, measurement()))
        self.assertIsNone(result.strategy)

    def test_optimized_exception_does_not_retry_and_quarantines(self):
        self.qualify(Strategy.CONTEXT)
        calls = []

        def adapter(request):
            calls.append(request)
            raise RuntimeError("adapter outcome unknown")

        with self.assertRaises(RuntimeError):
            self.runtime.run(self.request, adapter, replay_safe=True)
        self.assertEqual(len(calls), 1)
        self.assertFalse(self.runtime.activity()[0]["cost_complete"])
        result = self.runtime.run(self.request, lambda req: Outcome(req, measurement()))
        self.assertIsNone(result.strategy)

    def test_parallel_evaluations_share_one_baseline(self):
        from concurrent.futures import ThreadPoolExecutor
        from threading import Barrier
        from time import sleep

        barrier = Barrier(2)
        calls = []
        second_runtime = Aurolio(self.runtime.path)

        def adapter(request):
            calls.append(request)
            if request == self.request:
                sleep(.03)
                return Outcome(None, measurement(cost=str(len(calls))))
            return Outcome(None, measurement(cost=".7"))

        def evaluate(runtime, strategy):
            barrier.wait(timeout=2)
            return runtime.evaluate_pair(self.request, strategy, "shared", adapter)

        with ThreadPoolExecutor(max_workers=2) as pool:
            first = pool.submit(evaluate, self.runtime, Strategy.CONTEXT)
            second = pool.submit(evaluate, second_runtime, Strategy.TOOLS)
            pairs = first.result(timeout=3), second.result(timeout=3)
        self.assertEqual(len(calls), 3)
        self.assertEqual(calls.count(self.request), 1)
        self.assertEqual(pairs[0].baseline, pairs[1].baseline)
