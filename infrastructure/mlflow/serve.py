"""Start MLflow with a safely constructed PostgreSQL URL."""

import os

from sqlalchemy.engine import URL

database = URL.create(
    "postgresql+psycopg2",
    username="mlflow_app",
    password=os.environ["MLFLOW_DB_PASSWORD"],
    host="postgres",
    database="mlflow",
)
arguments = [
    "mlflow", "server", "--host", "0.0.0.0", "--port", "5000",
    "--backend-store-uri", database.render_as_string(hide_password=False),
    "--serve-artifacts", "--artifacts-destination", "s3://mlops-artifacts/experiments",
    "--allowed-hosts", "localhost:*,127.0.0.1:*,mlflow:5000",
]
os.execvp(arguments[0], arguments)
