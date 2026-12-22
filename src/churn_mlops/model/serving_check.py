"""Exercise a challenger and the rollback version through the real API in isolation."""

from functools import partial
from math import isclose
from uuid import UUID, uuid4

from fastapi.testclient import TestClient
from psycopg import sql

from churn_mlops.api.main import create_app
from churn_mlops.storage.predictions import prediction_pool

_SAMPLE = {
    "tenure": 12, "MonthlyCharges": 68.5, "TotalCharges": 822.0,
    "Contract": "Month-to-month", "InternetService": "DSL",
    "PaymentMethod": "Electronic check", "PaperlessBilling": "Yes",
    "OnlineSecurity": "No", "TechSupport": "No", "SeniorCitizen": 0, "Dependents": "No",
}


class ServingCheckFailed(ValueError):
    """A staging API response or durable log did not match its expected value."""


def _check_api(load_model, pool_factory):
    app = create_app(load_model, pool_factory)
    with TestClient(app) as client:
        model = app.state.model
        client.get("/health").raise_for_status()
        version = {"model_name": model.name, "model_version": model.version}
        if client.get("/model-version").raise_for_status().json() != version:
            raise ServingCheckFailed("API model version did not match the loaded model")
        info = client.get("/model-info").raise_for_status().json()
        if (info["model_uri"], info["run_id"], info["threshold"]) != (model.uri, model.run_id, model.threshold):
            raise ServingCheckFailed("API model URI, run or threshold did not match the loaded model")
        prediction = client.post("/predict", json=_SAMPLE).raise_for_status().json()
        probability = model.probability(_SAMPLE)
        if (not isclose(prediction["probability"], probability, rel_tol=0, abs_tol=1e-12)
                or prediction["prediction"] != int(probability > model.threshold)
                or any(prediction[name] != value for name, value in version.items())):
            raise ServingCheckFailed("API prediction did not match the loaded model")
        with app.state.pool.connection() as connection:
            row = connection.execute("""
                SELECT model_name, model_version, model_run_id, probability, threshold, prediction
                FROM prediction_logs WHERE prediction_id = %s
                """, (UUID(prediction["prediction_id"]),)).fetchone()
        if row != (model.name, model.version, model.run_id, prediction["probability"],
                   model.threshold, prediction["prediction"]):
            raise ServingCheckFailed("The API did not commit the expected prediction log")
        return {"status": "passed", "model_uri": model.uri, "model_version": model.version,
                "reason": "Health, model version, prediction and committed PostgreSQL log verified"}


def smoke_rollout(candidate, reload_baseline):
    """Reload V1 after testing the challenger, using a disposable log schema."""
    schema = f"phase8_smoke_{uuid4().hex}"
    checks = {}
    with prediction_pool() as admin:
        with admin.connection() as connection:
            connection.execute(sql.SQL("CREATE SCHEMA {}").format(sql.Identifier(schema)))
        try:
            pool_factory = partial(prediction_pool, schema=schema)
            for name, loader in (("staging_api", lambda: candidate), ("rollback", reload_baseline)):
                try:
                    checks[name] = _check_api(loader, pool_factory)
                except ServingCheckFailed as error:
                    checks[name] = {"status": "failed", "reason": str(error)}
                    break
                except Exception as error:
                    checks[name] = {"status": "blocked", "reason": f"API check could not complete ({type(error).__name__})"}
                    break
        finally:
            with admin.connection() as connection:
                connection.execute(sql.SQL("DROP SCHEMA {} CASCADE").format(sql.Identifier(schema)))
    return checks
