"""Exercise the Phase 2 services over the Compose network."""

from os import environ
from pathlib import Path
from tempfile import TemporaryDirectory
from urllib.request import urlopen

from mlflow import MlflowClient
import psycopg2

payload = b"churn-mlops phase 2\n"

with psycopg2.connect(
    host="postgres", dbname="churn_ops", user="churn_app",
    password=environ["CHURN_DB_PASSWORD"], connect_timeout=5,
) as connection:
    with connection.cursor() as cursor:
        cursor.execute("SELECT current_database(), current_user")
        if cursor.fetchone() != ("churn_ops", "churn_app"):
            raise RuntimeError("Unexpected PostgreSQL role or database")
print("OK PostgreSQL: churn_ops via churn_app", flush=True)

tracking = MlflowClient(tracking_uri="http://mlflow:5000")
name = "phase-2-smoke"
experiment = tracking.get_experiment_by_name(name)
experiment_id = experiment.experiment_id if experiment else tracking.create_experiment(name)
run_id = tracking.create_run(experiment_id).info.run_id
try:
    tracking.log_param(run_id, "phase", "2")
    if tracking.get_run(run_id).data.params.get("phase") != "2":
        raise RuntimeError("MLflow parameter did not round-trip")
    print("OK MLflow: tracking metadata round-trip", flush=True)
    with TemporaryDirectory() as upload, TemporaryDirectory() as download:
        marker = Path(upload, "connectivity.txt")
        marker.write_bytes(payload)
        tracking.log_artifact(run_id, str(marker))
        result = Path(tracking.download_artifacts(run_id, marker.name, download))
        if result.read_bytes() != payload:
            raise RuntimeError("MLflow artifact did not round-trip")
    print("OK MLflow -> MinIO: artifact round-trip via the server", flush=True)
    tracking.set_terminated(run_id)
except Exception:
    tracking.set_terminated(run_id, status="FAILED")
    raise

with urlopen("http://zenml:8080/health", timeout=5) as response:
    if response.status != 200:
        raise RuntimeError("ZenML readiness check failed")
print("OK ZenML: server health over the Compose network", flush=True)
