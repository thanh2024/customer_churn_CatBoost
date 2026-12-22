import json
from types import SimpleNamespace
import unittest
from unittest.mock import Mock
from uuid import uuid4

from scripts.run_pipeline import Pipeline


class PipelineTest(unittest.TestCase):
    def setUp(self):
        self.pipeline = Pipeline("http://mlflow", "http://api", 120)
        self.pipeline.save = Mock()
        self.pipeline.rollout = Mock()
        self.pipeline.job = Mock(side_effect=self.run_job)
        self.live_run = uuid4().hex
        self.live_version = "1"
        self.approval_status = "eligible_for_promotion"
        self.signal = "requested"
        self.batches = []
        self.pipeline.serving = SimpleNamespace(info=lambda: {
            "model_uri": f"models:/telco-churn-catboost/{self.live_version}", "run_id": self.live_run,
        })

    def new_batch(self):
        batch = {"batch_id": str(uuid4()), "period": "2026-12", "progress": {}}
        self.batches.append(batch)
        self.candidate = uuid4().hex
        self.monitoring = str(uuid4())
        return batch

    def run_job(self, service, *args, **kwargs):
        batch = self.batches[-1]
        if service == "monitoring":
            uri = args[args.index("--model-uri") + 1]
            return json.dumps({"batch_id": batch["batch_id"], "model_uri": uri, "status": "drift",
                               "run_id": self.monitoring, "min_rows": 100, "retraining": {"status": self.signal}})
        return "PHASE_8_RESULT " + json.dumps({
            "batch_id": batch["batch_id"], "baseline_mlflow_run_id": self.live_run,
            "monitoring_run_id": self.monitoring, "mlflow_run_id": self.candidate,
            "dataset_dvc_pointer": "dataset/pointer.csv.dvc", "sizes": {"train": 500},
            "approval": {"status": self.approval_status},
        })

    def test_two_batches_follow_the_serving_model_and_persist_before_promotion(self):
        first = self.new_batch()
        first_candidate = self.candidate

        def deploy(run_id):
            checkpoint = self.pipeline.save.call_args
            self.assertEqual(checkpoint.args[1]["candidate_run_id"], run_id)
            self.assertFalse(checkpoint.kwargs.get("completed", False))
            self.live_run = run_id
            self.live_version = "2"
            return {"status": "promoted"}

        self.pipeline.rollout.side_effect = deploy
        self.pipeline.process(first)
        self.assertEqual(self.live_run, first_candidate)
        second = self.new_batch()
        self.approval_status = "rejected"
        self.pipeline.process(second)
        self.pipeline.rollout.assert_called_once_with(first_candidate)
        monitor_args = self.pipeline.job.call_args_list[2].args
        self.assertIn("models:/telco-churn-catboost/2", monitor_args)
        self.assertIn(first_candidate, monitor_args)
        self.assertEqual(self.pipeline.save.call_args.args[1]["status"], "rejected")
        self.assertTrue(self.pipeline.save.call_args.kwargs["completed"])

    def test_missing_labels_skip_training_and_promotion(self):
        batch = self.new_batch()
        self.signal = "missing_labels"
        self.pipeline.process(batch)
        self.pipeline.job.assert_called_once()
        self.pipeline.rollout.assert_not_called()
        self.assertEqual(self.pipeline.save.call_args.args[1]["status"], "missing_labels")

    def test_resume_candidate_without_retraining(self):
        batch = self.new_batch()
        batch["progress"] = {"candidate_run_id": self.candidate, "status": "eligible_for_promotion"}
        self.pipeline.rollout.return_value = {"status": "rolled_back"}
        self.pipeline.process(batch)
        self.pipeline.job.assert_not_called()
        self.assertEqual(self.pipeline.save.call_args.args[1]["status"], "rolled_back")
        self.assertTrue(self.pipeline.save.call_args.kwargs["completed"])

    def test_blocked_evaluation_is_retried_without_promoting(self):
        batch = self.new_batch()
        self.approval_status = "blocked"
        self.pipeline.process(batch)
        self.pipeline.rollout.assert_not_called()
        progress = self.pipeline.save.call_args.args[1]
        self.assertEqual(progress["blocked_run_id"], self.candidate)
        self.assertNotIn("candidate_run_id", progress)
        self.assertFalse(self.pipeline.save.call_args.kwargs.get("completed", False))
