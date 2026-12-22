"""Validate a training CSV or Drive spool batches and publish their metadata."""

import argparse
from dataclasses import dataclass
from datetime import date
import hashlib
import json
import os
from pathlib import Path
from tempfile import NamedTemporaryFile
from uuid import UUID, uuid5

from churn_mlops.data.validation import DataQualityError, V1_SCHEMA, feature_definition, validate_csv
from churn_mlops.storage.database import connect_operations as _connect
from churn_mlops.storage.datasets import DATASETS, REPORTS, dataset_store, put_immutable

_TRAINING_NAMESPACE = UUID("c681eb23-7ef1-47c9-a07f-0e4b2d9ce84a")
_MIGRATIONS = Path("infrastructure/postgres/migrations")
_CONTRACT_REVISION = "pandera-v1"
_FEATURE_CONTRACT_REVISION = "pandera-v3"


@dataclass(frozen=True)
class Batch:
    batch_id: UUID
    kind: str
    path: Path
    checksum: str
    period: date | None = None


def _json(value: dict) -> bytes:
    return (json.dumps(value, ensure_ascii=False, sort_keys=True, indent=2) + "\n").encode()


def _record(connection, batch: Batch, report: dict) -> None:
    connection.execute(
        """
        INSERT INTO data_batches
            (batch_id, drive_batch_id, kind, period, checksum, raw_key, processed_key,
             report_key, quarantine_key, record_count, status, schema_version)
        VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s)
        ON CONFLICT (batch_id) DO UPDATE SET
            processed_key = excluded.processed_key, report_key = excluded.report_key,
            quarantine_key = excluded.quarantine_key, record_count = excluded.record_count,
            status = excluded.status, schema_version = excluded.schema_version, updated_at = now()
        """,
        (batch.batch_id, batch.batch_id if batch.period else None, batch.kind, batch.period,
         batch.checksum, report["raw_key"], report["processed_key"], report["report_key"],
         report["quarantine_key"], report["record_count"], report["status"], report["schema_version"]),
    )


def _write_version(content: bytes) -> Path:
    checksum = hashlib.sha256(content).hexdigest()
    output = Path("data/versioned/training") / f"telco-{checksum[:16]}.csv"
    output.parent.mkdir(parents=True, exist_ok=True)
    if output.exists():
        if output.read_bytes() != content:
            raise RuntimeError(f"Different training data already exists at {output}")
        return output
    with NamedTemporaryFile(dir=output.parent, prefix=".staging-", delete=False) as stream:
        temporary = Path(stream.name)
        try:
            stream.write(content)
            stream.flush()
            os.replace(temporary, output)
        finally:
            temporary.unlink(missing_ok=True)
    return output


def publish(connection, storage, batch: Batch, payload: bytes,
            features: dict[str, str] | None = None) -> str:
    if hashlib.sha256(payload).hexdigest() != batch.checksum:
        raise RuntimeError(f"Staged CSV checksum mismatch for {batch.batch_id}")
    revision = _FEATURE_CONTRACT_REVISION if batch.kind == "features" else _CONTRACT_REVISION
    schema_hash = hashlib.sha256(_json({"schema": revision, "features": features})).hexdigest()
    prefix = f"{batch.kind}/{batch.period.isoformat()[:7]}" if batch.period else "training"
    namespace = f"{prefix}/{batch.batch_id}"
    raw_key = f"raw/{namespace}/{batch.checksum}.csv"
    report_key = f"data-quality/{namespace}/{schema_hash}.json"
    put_immutable(storage, DATASETS, raw_key, payload, "text/csv")

    report = {
        "batch_id": str(batch.batch_id), "kind": batch.kind, "period": str(batch.period) if batch.period else None,
        "checksum": batch.checksum, "schema_version": f"{revision}:{schema_hash}",
        "raw_key": raw_key, "report_key": report_key, "processed_key": None, "quarantine_key": None,
        "record_count": None, "issues": [],
    }
    try:
        frame = validate_csv(payload, batch.kind, batch.period, features)
    except DataQualityError as error:
        report.update(status="quarantined", record_count=error.row_count, issues=error.issues,
                      quarantine_key=f"quarantine/{namespace}/{schema_hash}.json")
        put_immutable(storage, DATASETS, report["quarantine_key"], _json(report), "application/json")
    else:
        processed = frame.to_csv(index=False, lineterminator="\n").encode("utf-8")
        processed_key = f"processed/{namespace}/{schema_hash}.csv"
        put_immutable(storage, DATASETS, processed_key, processed, "text/csv")
        report.update(status="validated", record_count=len(frame), processed_key=processed_key)
        if batch.kind == "training":
            print(f"DVC input: {_write_version(processed)}", flush=True)
    put_immutable(storage, REPORTS, report_key, _json(report), "application/json")
    _record(connection, batch, report)
    print(f"{batch.batch_id}: {report['status']}, rows={report['record_count']}", flush=True)
    return report["status"]


def _migrate(connection) -> None:
    with connection.transaction():
        connection.execute("SELECT pg_advisory_xact_lock(%s)", (489713411209981210,))
        for migration in ("003_drive_collection.sql", "004_data_batches.sql"):
            connection.execute((_MIGRATIONS / migration).read_text(encoding="utf-8"))


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    seed = commands.add_parser("training", help="validate and stage a labeled Telco training CSV")
    seed.add_argument("file", type=Path)
    staged = commands.add_parser("staged", help="validate snapshots collected by Phase 3")
    staged.add_argument("--kind", choices=("features", "labels"))
    staged.add_argument("--pending", action="store_true", help="process only unpublished snapshots")
    staged.add_argument("--schema", type=Path, default=V1_SCHEMA)
    commands.add_parser("migrate", help="initialize PostgreSQL dataset catalog only")
    args = parser.parse_args()

    with _connect() as connection:
        _migrate(connection)
        if args.command == "migrate":
            return 0
        storage = dataset_store()
        if args.command == "training":
            payload = args.file.read_bytes()
            checksum = hashlib.sha256(payload).hexdigest()
            batch = Batch(uuid5(_TRAINING_NAMESPACE, checksum), "training", args.file, checksum)
            return int(publish(connection, storage, batch, payload) != "validated")

        rows = connection.execute(
            """
            SELECT d.batch_id, d.kind, d.period, d.checksum, d.staged_path
            FROM drive_file_versions d
            WHERE (%(kind)s::text IS NULL OR d.kind = %(kind)s)
              AND (NOT %(pending)s OR NOT EXISTS (
                  SELECT 1 FROM data_batches b WHERE b.batch_id = d.batch_id
              ))
            ORDER BY d.collected_at, d.batch_id
            """,
            {"kind": args.kind, "pending": args.pending},
        ).fetchall()
        if not rows:
            print("No Drive batches in staging")
            return 0
        schema = feature_definition(args.schema) if args.schema.is_file() and any(
            row[1] == "features" for row in rows
        ) else None
        spool = Path("/var/lib/churn/drive-spool")
        failed = False
        for batch_id, kind, period, checksum, staged_path in rows:
            if kind == "features" and schema is None:
                print(f"{batch_id}: pending actual V1 feature contract ({args.schema})")
                failed = True
                continue
            batch = Batch(batch_id, kind, spool / staged_path, checksum, period)
            status = publish(connection, storage, batch, batch.path.read_bytes(),
                             schema if kind == "features" else None)
            failed |= not args.pending and status != "validated"
        return int(failed)


if __name__ == "__main__":
    raise SystemExit(main())
