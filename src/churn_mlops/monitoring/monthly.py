"""Monitor monthly feature batches against the deployed model and its reference."""

import argparse
from datetime import date, datetime, timezone
from functools import lru_cache
from hashlib import sha256
from importlib.metadata import version
from io import BytesIO
import json
import logging
import os
from pathlib import Path
import re
import signal
from tempfile import TemporaryDirectory
from uuid import UUID, uuid4

import pandas as pd
import mlflow
from apscheduler.schedulers.blocking import BlockingScheduler
from psycopg.rows import dict_row
from psycopg.types.json import Jsonb
import yaml

from churn_mlops.data.preprocessing import prepare_features
from churn_mlops.data.validation import DataQualityError, V1_SCHEMA, feature_definition, validate_csv
from churn_mlops.data.versioning import restore_snapshot
from churn_mlops.model.evaluate import classification_metrics, matrix
from churn_mlops.model.lineage import candidate_snapshot, candidate_training_data
from churn_mlops.model.predict import load_serving_model
from churn_mlops.monitoring.drift import classify_psi, evaluate_drift
from churn_mlops.storage.database import connect_operations
from churn_mlops.storage.datasets import DATASETS, REPORTS, dataset_store, put_immutable, read_verified

LOG = logging.getLogger(__name__)
_MIGRATION = Path("infrastructure/postgres/migrations/007_monitoring_runs.sql")
_LOCK = 2170227
_EVIDENTLY_VERSION = version("evidently")
_REPORT_REVISION = 3
_PREDICTION_COLUMN = "churn_probability"
_load_model = lru_cache(maxsize=2)(load_serving_model)


def parse_month(value: str) -> date:
    if not re.fullmatch(r"\d{4}-(0[1-9]|1[0-2])", value):
        raise argparse.ArgumentTypeError("expected YYYY-MM")
    try:
        return date.fromisoformat(f"{value}-01")
    except ValueError as error:
        raise argparse.ArgumentTypeError("expected a valid calendar month") from error


def migrate(connection) -> None:
    with connection.transaction():
        connection.execute("SELECT pg_advisory_xact_lock(%s, 0)", (_LOCK,))
        connection.execute(_MIGRATION.read_text(encoding="utf-8"))


def _json(payload: dict) -> bytes:
    return json.dumps(payload, sort_keys=True, ensure_ascii=False, allow_nan=False).encode()


def _candidates(connection, period: date, batch_id: UUID | None) -> list[dict]:
    with connection.cursor(row_factory=dict_row) as cursor:
        cursor.execute(
            """
            SELECT batch_id, checksum, processed_key, schema_version
            FROM data_batches
            WHERE period = %(period)s AND kind = 'features' AND status = 'validated'
              AND processed_key IS NOT NULL
              AND (%(batch)s::uuid IS NULL OR batch_id = %(batch)s)
            ORDER BY batch_id
            """,
            {"period": period, "batch": batch_id},
        )
        return cursor.fetchall()


def _registered_model(config: dict, schema: dict):
    pinned = re.fullmatch(r"models:/([^/]+)/([1-9][0-9]*)", config["model_uri"])
    if pinned is None:
        raise ValueError("Monitoring requires a pinned numeric MLflow model version")
    model = _load_model(os.environ["MLFLOW_TRACKING_URI"], *pinned.groups())
    if config.get("model_run_id", model.run_id) != model.run_id:
        raise RuntimeError("The model run does not match the serving version")
    if model.schema_version != schema["schema_version"] or list(model.features.items()) != list(schema["features"].items()):
        raise RuntimeError("Registry model does not match the monitoring feature schema")
    return model


def select_live_model(config, schema, model_uri, run_id):
    active = {**config, "model_uri": model_uri, "model_run_id": run_id}
    model = _registered_model(active, schema)
    if model.version != "1":
        reference = candidate_snapshot(mlflow.MlflowClient(), model.run_id)
        active.update(reference_pointer=reference["dataset_dvc_pointer"],
                      reference_sha256=reference["processed_sha256"], reference_run_id=model.run_id)
    elif model_uri != config["model_uri"]:
        raise ValueError("V1 does not match the configured reference")
    return active


def _materialize_current(
    storage, batch: dict, period: date, schema: dict,
) -> tuple[pd.DataFrame, pd.Series | None, int]:
    payload = read_verified(storage, DATASETS, batch["processed_key"])
    current = validate_csv(payload, "features", period, schema["features"])
    cohort = schema["cohort"]
    eligible = current.loc[current[cohort["column"]].isin(cohort["allowed"])]
    return prepare_features(eligible, schema["features"]), eligible.get("Churn"), len(current) - len(eligible)


def _evaluate(storage, batch: dict, period: date, config: dict, schema: dict, summary: dict):
    try:
        current, labels, excluded = _materialize_current(storage, batch, period, schema)
    except DataQualityError as error:
        summary.update(status="invalid_data", current_rows=error.row_count, issues=error.issues)
        return None, None
    summary.update(current_rows=len(current), cohort_excluded_rows=excluded)
    enough_rows = len(current) >= config["min_rows"]
    if enough_rows or (labels is not None and len(labels)):
        model = _registered_model(config, schema)
        summary["model_run_id"] = model.run_id
        current[_PREDICTION_COLUMN] = model.probabilities(current)
    if labels is None:
        summary["performance"] = {"status": "missing_labels"}
    elif len(labels):
        probabilities = current[_PREDICTION_COLUMN].to_numpy()
        summary["performance"] = {
            "status": "evaluated", "source": "batch_churn_column", "labeled_rows": len(labels),
            "class_counts": {str(label): int(count) for label, count in labels.value_counts().items()},
            "metrics": classification_metrics(labels.to_numpy(), probabilities, model.threshold, allow_single_class=True),
            "confusion_matrix": matrix(labels.to_numpy(), probabilities, model.threshold),
            "decision_threshold": model.threshold,
        }
    if not enough_rows:
        summary.update(status="insufficient_data", reason="cohort_below_minimum_rows")
        return None, None
    if config.get("reference_run_id"):
        features, partitions = candidate_training_data(mlflow.MlflowClient(), model.run_id, schema)
        reference = features.loc[partitions.loc[partitions["partition"] == "train", "source_row"]].copy()
    else:
        reference_payload = restore_snapshot(Path(config["reference_pointer"]), config["reference_sha256"])
        reference = prepare_features(pd.read_csv(BytesIO(reference_payload)), schema["features"])
    if len(reference) < config["min_rows"]:
        raise RuntimeError("Pinned training reference does not have enough rows")

    reference[_PREDICTION_COLUMN] = model.probabilities(reference)
    threshold = config["psi_threshold"]
    try:
        snapshot, raw, scores = evaluate_drift(
            reference, current, {**schema["features"], _PREDICTION_COLUMN: "number"}, threshold,
        )
        prediction_psi = scores.pop(_PREDICTION_COLUMN)
        prediction_drift = bool(classify_psi({_PREDICTION_COLUMN: prediction_psi}, threshold))
        flagged = classify_psi(scores, threshold)
    except ValueError:
        summary.update(status="invalid_data", reason="psi_not_computable")
        return None, None
    summary.update(
        status="drift" if flagged else "no_drift", reference_rows=len(reference),
        drifted_columns=len(flagged), drifted_share=len(flagged) / len(scores),
        scores={name: {"psi": score, "drift": name in flagged} for name, score in scores.items()},
        prediction_drift={
            "status": "drift" if prediction_drift else "no_drift", "psi": prediction_psi,
            "psi_threshold": threshold, "decision_threshold": model.threshold,
            "reference_positive_rate": float(reference[_PREDICTION_COLUMN].gt(model.threshold).mean()),
            "current_positive_rate": float(current[_PREDICTION_COLUMN].gt(model.threshold).mean()),
        },
    )
    exceeded = [name for name, psi in scores.items() if psi > threshold]
    if not exceeded:
        retraining_status = "not_requested"
    elif labels is None:
        retraining_status = "missing_labels"
    elif labels.nunique() < 2:
        retraining_status = "missing_class"
    else:
        retraining_status = "requested"
    summary["retraining"] = {"status": retraining_status, "features_above_threshold": exceeded}
    return snapshot, raw


def _record(connection, run_key: str, period: date, batch: dict | None, summary: dict) -> None:
    connection.execute(
        """
        INSERT INTO monitoring_runs
            (run_id, run_key, period, batch_id, model_uri, reference_version, schema_version,
             threshold, status, current_rows, drifted_columns, report_json_uri, report_html_uri, summary)
        VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s)
        """,
        (UUID(summary["run_id"]), run_key, period, batch["batch_id"] if batch else None,
         summary["model_uri"], summary["reference_sha256"], summary["schema_version"],
         summary["threshold"], summary["status"], summary.get("current_rows"),
         summary.get("drifted_columns"), summary.get("report_json_uri"), summary.get("report_html_uri"),
         Jsonb(summary)),
    )


def run_month(connection, storage, period: date, config: dict, schema: dict,
              requested_batch: UUID | None = None) -> dict:
    month = period.isoformat()[:7]
    with connection.transaction():
        connection.execute("SELECT pg_advisory_xact_lock(%s, %s)", (_LOCK, period.year * 100 + period.month))
        candidates = _candidates(connection, period, requested_batch)
        batch = candidates[0] if len(candidates) == 1 else None
        sources = [
            [str(row["batch_id"]), row["checksum"], row["processed_key"], row["schema_version"]]
            for row in candidates
        ]
        run_key = sha256(_json({
            "report_revision": _REPORT_REVISION,
            "month": month, "requested_batch": str(requested_batch) if not batch else None,
            "sources": sources,
            "config": {key: value for key, value in config.items() if key != "poll_interval_minutes"},
            "schema": schema,
            "feature_order": list(schema["features"]), "evidently": _EVIDENTLY_VERSION,
        })).hexdigest()
        previous = connection.execute(
            "SELECT summary FROM monitoring_runs WHERE run_key = %s AND status <> 'error'",
            (run_key,),
        ).fetchone()
        if previous:
            return {**previous[0], "reused": True}

        summary = {
            "run_id": str(uuid4()), "month": month, "model_uri": config["model_uri"],
            "schema_version": schema["schema_version"],
            "reference_pointer": config["reference_pointer"],
            "reference_sha256": config["reference_sha256"],
            "reference_run_id": config.get("reference_run_id"),
            "method": "psi", "threshold": config["psi_threshold"], "min_rows": config["min_rows"],
            "evidently_version": _EVIDENTLY_VERSION,
            "batch_id": str(batch["batch_id"]) if batch else None,
            "candidate_batch_ids": [item[0] for item in sources],
            "processed_key": batch["processed_key"] if batch else None,
            "batch_sha256": batch["checksum"] if batch else None,
            "prediction_drift": {"status": "unavailable"},
            "performance": {"status": "unavailable"},
            "retraining": {"status": "unavailable"},
        }
        prefix = f"evidently/data-drift/{month}/{summary['run_id']}"
        try:
            snapshot = raw = None
            if batch:
                snapshot, raw = _evaluate(storage, batch, period, config, schema, summary)
            else:
                summary["status"] = "ambiguous_batch" if candidates else "no_validated_batch"
            if snapshot is not None:
                with TemporaryDirectory(prefix="churn-evidently-") as directory:
                    path = Path(directory) / "report.html"
                    snapshot.save_html(str(path))
                    put_immutable(storage, REPORTS, f"{prefix}/report.html", path.read_bytes(), "text/html")
                summary["report_html_uri"] = f"s3://{REPORTS}/{prefix}/report.html"
            summary["report_json_uri"] = f"s3://{REPORTS}/{prefix}/report.json"
            put_immutable(
                storage, REPORTS, f"{prefix}/report.json",
                _json({"summary": summary, "evidently": raw}), "application/json",
            )
        except Exception as error:
            LOG.exception("Monitoring failed for month %s", month)
            summary.update(status="error", reason=type(error).__name__)
            summary["retraining"] = {"status": "unavailable"}
            summary.pop("report_json_uri", None)
        _record(connection, run_key, period, batch, summary)
        return summary


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--month", type=parse_month)
    mode.add_argument("--watch", action="store_true", help="check months with approved feature batches on a schedule")
    parser.add_argument("--batch-id", type=UUID, help="select an approved batch when a month has several")
    parser.add_argument("--model-uri", help="numeric Registry URI of the model serving this run")
    parser.add_argument("--model-run-id", type=UUID, help="training run currently serving the API")
    args = parser.parse_args()
    if args.watch and args.batch_id:
        parser.error("--batch-id requires --month")
    if bool(args.model_uri) != bool(args.model_run_id) or (args.watch and args.model_uri):
        parser.error("--model-uri and --model-run-id must be used together with --month")
    logging.basicConfig(level=logging.INFO)
    config = yaml.safe_load(Path("configs/monitoring.yaml").read_text(encoding="utf-8"))
    schema = json.loads(V1_SCHEMA.read_text(encoding="utf-8"))
    schema["features"] = feature_definition(V1_SCHEMA)
    if args.model_uri:
        config = select_live_model(config, schema, args.model_uri, args.model_run_id.hex)
    with connect_operations() as connection:
        migrate(connection)
        if not args.watch:
            result = run_month(connection, dataset_store(), args.month, config, schema, args.batch_id)
            print(_json(result).decode(), flush=True)
            return int(result["status"] not in ("drift", "no_drift"))

    def scan() -> None:
        with connect_operations() as connection:
            periods = connection.execute(
                """
                SELECT DISTINCT period FROM data_batches
                WHERE kind = 'features' AND status = 'validated' AND period IS NOT NULL
                ORDER BY period
                """
            ).fetchall()
            storage = dataset_store()
            for (period,) in periods:
                result = run_month(connection, storage, period, config, schema)
                if not result.get("reused"):
                    LOG.info("Monitoring %s: %s (run %s)", result["month"], result["status"], result["run_id"])

    scheduler = BlockingScheduler(timezone=timezone.utc)
    scheduler.add_job(
        scan, "interval", minutes=config["poll_interval_minutes"],
        next_run_time=datetime.now(timezone.utc), max_instances=1, coalesce=True,
    )

    def shutdown(_signum, _frame):
        if scheduler.running:
            scheduler.shutdown(wait=True)

    signal.signal(signal.SIGTERM, shutdown)
    signal.signal(signal.SIGINT, shutdown)
    scheduler.start()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
