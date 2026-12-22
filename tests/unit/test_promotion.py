import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import Mock, call, patch

from scripts.promote_model import Promotion, Registry


class PromotionTest(unittest.TestCase):
    def setUp(self):
        directory = TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.journal = Path(directory.name) / "pending.json"
        self.registry = Mock()
        self.serving = Mock()
        self.identity = {"run_id": "candidate", "model_name": "churn", "baseline_version": "1",
                         "model_id": "m-candidate", "report_sha256": "a" * 64}
        self.approval = {**self.identity, "approved_by": "reviewer"}
        self.registry.eligible.return_value = None, {"promotion.approval": json.dumps(self.approval)}, self.identity
        self.registry.alias.return_value = "1"
        self.registry.version.return_value = {"run_id": "v1"}
        self.registry.register.return_value = "2"
        self.serving.info.return_value = {"model_name": "churn", "model_version": "1", "run_id": "v1",
                                          "model_uri": "models:/churn/1"}
        self.promotion = Promotion(self.registry, self.serving, self.journal)

    def test_no_approval_prevents_any_serving_change(self):
        self.registry.eligible.return_value = None, {}, self.identity
        with self.assertRaisesRegex(ValueError, "No explicit approval"):
            self.promotion.promote("candidate")
        self.registry.register.assert_not_called()
        self.registry.set_alias.assert_not_called()
        self.serving.restart.assert_not_called()

    def test_rejected_run_cannot_be_approved(self):
        registry = Registry("http://unused")
        with patch.object(registry, "call", return_value={"run": {
            "info": {"status": "FINISHED"}, "data": {"tags": [{"key": "model.approval", "value": "rejected"}]},
        }}), patch.object(registry, "tag") as write:
            with self.assertRaisesRegex(ValueError, "not eligible"):
                registry.approve("candidate", "test")
            write.assert_not_called()

    def test_success_persists_only_candidate_alias(self):
        result = self.promotion.promote("candidate")
        self.assertEqual(result["status"], "promoted")
        self.registry.set_alias.assert_called_once_with("churn", "2")
        self.serving.preflight.assert_has_calls([call("churn", "2", "candidate"), call("churn", "1", "v1")])
        self.serving.smoke.assert_called_once_with("churn", "2", "candidate")
        self.registry.record.assert_called_once_with(result)
        self.assertFalse(self.journal.exists())

    def test_failed_smoke_restores_and_verifies_previous_version(self):
        self.serving.smoke.side_effect = [RuntimeError("wrong version"), None]
        result = self.promotion.promote("candidate")
        self.assertEqual(result["status"], "rolled_back")
        self.assertEqual(result["deployment_error"], "wrong version")
        self.registry.set_alias.assert_has_calls([call("churn", "2"), call("churn", "1")])
        self.serving.smoke.assert_has_calls([call("churn", "2", "candidate"), call("churn", "1", "v1")])
        self.assertEqual(self.serving.restart.call_count, 2)
        self.assertFalse(self.journal.exists())

    def test_failed_rollback_keeps_journal_for_recovery(self):
        self.serving.smoke.side_effect = [RuntimeError("candidate failed"), RuntimeError("old API unavailable")]
        with self.assertRaisesRegex(RuntimeError, "recover"):
            self.promotion.promote("candidate")
        self.assertEqual(json.loads(self.journal.read_text())["status"], "rollback_failed")
        self.serving.smoke.side_effect = None
        self.assertEqual(self.promotion.recover()["status"], "rolled_back")
        self.assertFalse(self.journal.exists())
