import json
import os
from datetime import date, datetime
from types import SimpleNamespace
import unittest
from unittest.mock import patch
from urllib.error import HTTPError
from urllib.request import Request, urlopen
from uuid import UUID, uuid4

from fastapi import HTTPException
import mlflow
import pandas as pd
import psycopg

from churn_mlops.api import main
from churn_mlops.api.schemas import PredictionRequest
from churn_mlops.storage.predictions import prediction_pool

_SAMPLE = {
    "tenure": 12,
    "MonthlyCharges": 68.50,
    "TotalCharges": 822.00,
    "Contract": "Month-to-month",
    "InternetService": "DSL",
    "PaymentMethod": "Electronic check",
    "PaperlessBilling": "Yes",
    "OnlineSecurity": "No",
    "TechSupport": "No",
    "SeniorCitizen": 0,
    "Dependents": "No",
}


def call(path, payload=None):
    request = Request(
        os.environ.get("CHURN_API_URL", "http://api:8000") + path,
        data=json.dumps(payload).encode() if payload is not None else None,
        headers={"Content-Type": "application/json"},
    )
    try:
        response = urlopen(request, timeout=10)
    except HTTPError as error:
        response = error
    with response:
        return response.status, json.load(response)


@unittest.skipUnless(os.environ.get("SERVING_TEST_SERVICES") == "1", "requires live Compose services")
class ServingIntegrationTest(unittest.TestCase):
    def test_health_contract_and_version(self):
        self.assertEqual(call("/health"), (200, {"status": "ok", "model_loaded": True, "database": "ok"}))
        status, version = call("/model-version")
        self.assertEqual(status, 200)
        self.assertEqual(version, {"model_name": "telco-churn-catboost", "model_version": "1"})
        status, info = call("/model-info")
        self.assertEqual(status, 200)
        self.assertEqual(info["model_uri"], "models:/telco-churn-catboost/1")
        self.assertEqual(len(info["features"]), 11)
        self.assertAlmostEqual(info["threshold"], 0.41213058389176027, places=14)

    def test_predictions_match_registry_and_are_committed(self):
        mlflow.set_tracking_uri(os.environ["MLFLOW_TRACKING_URI"])
        native = mlflow.catboost.load_model("models:/telco-churn-catboost/1")
        sample_id = f"phase6-check-{uuid4()}"
        snapshot = "2026-03-01"
        recorded = []
        with prediction_pool() as pool:
            try:
                for features in (
                    _SAMPLE,
                    {**_SAMPLE, "tenure": 0, "TotalCharges": None},
                ):
                    status, result = call("/predict", {
                        **features, "customer_id": sample_id, "snapshot_date": snapshot,
                    })
                    self.assertEqual(status, 200, result)
                    identifier = UUID(result["prediction_id"])
                    recorded.append(identifier)
                    typed = dict(features)
                    if typed["TotalCharges"] is None:
                        typed["TotalCharges"] = 0.0
                    frame = pd.DataFrame([typed], columns=native.feature_names_)
                    self.assertAlmostEqual(result["probability"], native.predict_proba(frame)[0, 1], places=13)
                    self.assertEqual(result["prediction"], int(native.predict(frame)[0]))
                    with pool.connection() as connection:
                        row = connection.execute(
                            """
                            SELECT customer_id, snapshot_date, model_name, model_version,
                                   model_run_id, probability, prediction, predicted_at
                            FROM prediction_logs WHERE prediction_id = %s
                            """, (identifier,),
                        ).fetchone()
                    self.assertIsNotNone(row)
                    self.assertEqual(row, (
                        sample_id, date.fromisoformat(snapshot), result["model_name"],
                        result["model_version"], call("/model-info")[1]["run_id"],
                        result["probability"], result["prediction"],
                        datetime.fromisoformat(result["predicted_at"]),
                    ))
            finally:
                if recorded:
                    with pool.connection() as connection:
                        connection.execute("DELETE FROM prediction_logs WHERE prediction_id = ANY(%s)", (recorded,))

    def test_invalid_payloads_return_422_without_writing_a_log(self):
        sample_id = f"phase6-invalid-{uuid4()}"
        for fields in (
            {"TotalCharges": None}, {"tenure": "12"}, {"SeniorCitizen": True},
            {"InternetService": "No"}, {"MonthlyCharges": -1}, {"unknown": 4},
        ):
            with self.subTest(fields=fields):
                self.assertEqual(call("/predict", {**_SAMPLE, **fields, "customer_id": sample_id})[0], 422)
        with prediction_pool() as pool, pool.connection() as connection:
            count = connection.execute(
                "SELECT count(*) FROM prediction_logs WHERE customer_id = %s", (sample_id,),
            ).fetchone()[0]
        self.assertEqual(count, 0)


class ServingErrorTest(unittest.TestCase):
    def test_database_error_is_reported_as_service_unavailable(self):
        model = SimpleNamespace(
            name="telco-churn-catboost", version="1", run_id="fixture",
            threshold=0.4, probability=lambda _: 0.5,
        )
        request = SimpleNamespace(app=SimpleNamespace(state=SimpleNamespace(model=model, pool=None)))
        with patch.object(main, "record_prediction", side_effect=psycopg.OperationalError("fixture")):
            with self.assertRaises(HTTPException) as response:
                main.predict(PredictionRequest(**_SAMPLE), request)
        self.assertEqual(response.exception.status_code, 503)
