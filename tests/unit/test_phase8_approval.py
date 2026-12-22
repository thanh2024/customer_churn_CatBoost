import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch

import numpy as np
import pandas as pd

from churn_mlops.model.approval import compare_quality, review_candidate


class ApprovalTest(unittest.TestCase):
    def test_paired_ap_and_operating_guards(self):
        labels = np.array([0, 1] * 20)
        baseline = 1 - labels
        challenger = labels
        groups = np.arange(len(labels))
        models = {"v1": {"metrics": {"average_precision": 0.5, "recall": 0.8, "precision": 0.7}},
                  "challenger": {"metrics": {"average_precision": 1.0, "recall": 0.7, "precision": 0.7}}}
        checks = compare_quality(labels, baseline, challenger, groups, models)
        self.assertEqual(checks["average_precision"]["status"], "passed")
        self.assertEqual(checks["recall"]["status"], "failed")
        self.assertEqual(checks["precision"]["status"], "passed")
        tied = compare_quality(labels, challenger, challenger, groups, models)
        self.assertEqual(tied["average_precision"]["ci95"], [0.0, 0.0])
        self.assertEqual(tied["average_precision"]["status"], "failed")

    def test_quality_failure_keeps_v1_and_records_reason(self):
        client = Mock()
        baseline = SimpleNamespace(uri="models:/churn/1")
        comparison = {"mlflow_run_id": "run", "model_uri": "models:/candidate", "models": {}}
        quality = {metric: {"status": "passed", "reason": "passed"} for metric in ("average_precision", "precision")}
        quality["recall"] = {"status": "failed", "reason": "below incumbent"}
        with patch("churn_mlops.model.approval._common_test", return_value=([0], [1], [0])), \
             patch("churn_mlops.model.approval._verified_scores", return_value=(Mock(), {"v1": [0], "challenger": [0]})), \
             patch("churn_mlops.model.approval.compare_quality", return_value=quality), \
             patch("churn_mlops.model.serving_check.smoke_rollout") as smoke:
            report = review_candidate(client, comparison, Mock(), pd.Series([0, 1]), baseline, Mock(), Mock())
        smoke.assert_not_called()
        self.assertEqual(report["status"], "rejected")
        self.assertEqual(report["blocking_checks"], ["recall"])
        self.assertEqual(report["selected_for_serving"], baseline.uri)
        client.log_dict.assert_called_once_with("run", report, "evaluation/approval.json")

    def test_promotion_eligibility_requires_api_and_rollback(self):
        baseline = SimpleNamespace(uri="models:/churn/1")
        comparison = {"mlflow_run_id": "run", "model_uri": "models:/candidate", "models": {}}
        quality = {metric: {"status": "passed", "reason": "passed"}
                   for metric in ("average_precision", "recall", "precision")}
        with patch("churn_mlops.model.approval._common_test", return_value=([0], [1], [0])), \
             patch("churn_mlops.model.approval._verified_scores", return_value=(Mock(), {"v1": [0], "challenger": [0]})), \
             patch("churn_mlops.model.approval.compare_quality", return_value=quality), \
             patch("churn_mlops.model.serving_check.smoke_rollout") as smoke:
            for rollback, expected in (("blocked", "blocked"), ("passed", "eligible_for_promotion")):
                smoke.return_value = {"staging_api": {"status": "passed"}, "rollback": {"status": rollback}}
                result = review_candidate(Mock(), comparison, Mock(), pd.Series([0, 1]), baseline, Mock(), Mock())
                self.assertEqual(result["status"], expected)
                self.assertEqual(result["selected_for_serving"], baseline.uri)
