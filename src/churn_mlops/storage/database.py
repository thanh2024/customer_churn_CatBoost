"""Application PostgreSQL connection shared by dataset and monitoring jobs."""

import os

import psycopg


def connect_operations() -> psycopg.Connection:
    return psycopg.connect(
        host=os.environ.get("DRIVE_DB_HOST", "postgres"),
        dbname=os.environ.get("DRIVE_DB_NAME", "churn_ops"),
        user=os.environ.get("DRIVE_DB_USER", "churn_app"),
        password=os.environ["CHURN_DB_PASSWORD"],
        connect_timeout=10, autocommit=True,
    )
