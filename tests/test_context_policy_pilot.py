import unittest

from aurolio.context_policy import FEATURES, fit_policy
from aurolio.context_policy_pilot import build_cases, features, views


class ContextPolicyPilotTests(unittest.TestCase):
    def test_frozen_development_and_validation_cases_are_disjoint(self):
        train = build_cases("train")
        validation = build_cases("validation")
        self.assertEqual(len(train), 30)
        self.assertEqual(len(validation), 18)
        self.assertTrue({case.task_id for case in train}.isdisjoint(c.task_id for c in validation))
        self.assertTrue({case.answer for case in train}.isdisjoint(c.answer for c in validation))
        self.assertEqual({case.workload for case in validation}, {"code", "research", "support"})
        for case in train + validation:
            self.assertNotIn(case.answer, case.query)
            self.assertEqual(len(features(case)), len(FEATURES))
            self.assertLess(len(views(case)["compact"]), len(views(case)["full"]))

    def test_fitted_weights_learn_a_signal_and_handle_one_class(self):
        positive = (0.0, 1.0, 0.0, 0.0)
        negative = (1.0, 0.0, 1.0, 1.0)
        policy = fit_policy([(positive, True), (negative, False)] * 5)
        self.assertTrue(policy.use_compact(positive))
        self.assertFalse(policy.use_compact(negative))
        self.assertNotEqual(policy.weights, (0.0,) * len(FEATURES))
        self.assertFalse(fit_policy([(positive, False)]).use_compact(positive))

    def test_structured_answer_is_graded_without_sending_answer_to_model(self):
        from unittest.mock import patch

        from aurolio.context_policy_pilot import _attempt

        case = build_cases("diagnostic")[0]
        response = {"message": {"content": '{"answer": "' + case.answer + '"}'},
                    "prompt_eval_count": 200, "eval_count": 12, "done_reason": "stop"}
        with patch("aurolio.context_policy_pilot._call", return_value=response) as call:
            result = _attempt(case, "full", "qwen3:4b", 1000, structured=True)
        self.assertTrue(result["success"])
        payload = call.call_args.args[2]
        self.assertNotIn(case.answer, str(payload["format"]))
        self.assertEqual(result["done_reason"], "stop")
