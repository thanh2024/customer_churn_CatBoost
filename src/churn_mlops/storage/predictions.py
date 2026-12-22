"""Persist successful API predictions in PostgreSQL."""

from datetime import date, datetime
import os
from pathlib import Path
from uuid import UUID

from psycopg.conninfo import make_conninfo
from psycopg_pool import ConnectionPool

_MIGRATION = Path("infrastructure/postgres/migrations/006_prediction_logs.sql")


def prediction_pool(*, schema: str | None = None) -> ConnectionPool:
    options = "-c statement_timeout=3000"
    if schema is not None:
        if not schema.isidentifier():
            raise ValueError("Invalid prediction log schema")
        options += f" -c search_path={schema}"
    return ConnectionPool(
        make_conninfo(
            host=os.environ.get("CHURN_DB_HOST", "postgres"),
            port=os.environ.get("CHURN_DB_PORT", "5432"),
            dbname=os.environ.get("CHURN_DB_NAME", "churn_ops"),
            user=os.environ.get("CHURN_DB_USER", "churn_app"),
            password=os.environ["CHURN_DB_PASSWORD"],
            connect_timeout=3,
            options=options,
        ),
        min_size=1, max_size=4, timeout=3, open=False,
        check=ConnectionPool.check_connection,
    )


def migrate_prediction_logs(pool: ConnectionPool) -> None:
    with pool.connection() as connection:
        connection.execute("SELECT pg_advisory_xact_lock(%s)", (489713411209981216,))
        connection.execute(_MIGRATION.read_text(encoding="utf-8"))


def record_prediction(
    pool: ConnectionPool, *, prediction_id: UUID, customer_id: str | None,
    snapshot_date: date | None, model_name: str, model_version: str, run_id: str,
    probability: float, threshold: float, prediction: int,
) -> datetime:
    with pool.connection() as connection:
        result = connection.execute(
            """
            INSERT INTO prediction_logs
                (prediction_id, customer_id, snapshot_date, model_name, model_version,
                 model_run_id, probability, threshold, prediction)
            VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s)
            RETURNING predicted_at
            """,
            (prediction_id, customer_id, snapshot_date, model_name, model_version,
             run_id, probability, threshold, prediction),
        ).fetchone()
    return result[0]
