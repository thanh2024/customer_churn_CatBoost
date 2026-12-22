"""CLI and APScheduler entry point for the Drive collector."""

import argparse
from datetime import datetime, timezone
import logging
import os
from pathlib import Path
import signal

from apscheduler.schedulers.blocking import BlockingScheduler
import psycopg

from churn_mlops.data_collection.google_drive import GoogleDrive
from churn_mlops.data_collection.ingestion import collect
from churn_mlops.storage.metadata import SyncHistory


def connect_database() -> psycopg.Connection:
    return psycopg.connect(
        host=os.environ.get("DRIVE_DB_HOST", "postgres"),
        port=os.environ.get("DRIVE_DB_PORT", "5432"),
        dbname=os.environ.get("DRIVE_DB_NAME", "churn_ops"),
        user=os.environ.get("DRIVE_DB_USER", "churn_app"),
        password=os.environ["CHURN_DB_PASSWORD"],
        connect_timeout=10,
        autocommit=True,
    )


def build_scheduler(scan, minutes: int) -> BlockingScheduler:
    scheduler = BlockingScheduler(timezone=timezone.utc)
    scheduler.add_job(
        scan, "interval", minutes=minutes, id="google-drive-scan",
        next_run_time=datetime.now(timezone.utc), max_instances=1, coalesce=True,
    )
    return scheduler


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--once", action="store_true", help="scan Drive now and exit")
    mode.add_argument("--migrate", action="store_true", help="apply the sync catalog schema and exit")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s %(message)s")
    logging.getLogger("googleapiclient").setLevel(logging.ERROR)

    if not args.migrate and not os.environ.get("GOOGLE_DRIVE_FOLDER_ID"):
        parser.error("set GOOGLE_DRIVE_FOLDER_ID before scanning")
    migration = Path(os.environ.get(
        "DRIVE_MIGRATION_PATH", "infrastructure/postgres/migrations/003_drive_collection.sql"
    ))
    with connect_database() as connection:
        SyncHistory(connection).migrate(migration)
    if args.migrate:
        return 0

    identity_path = os.environ.get("GOOGLE_DRIVE_CREDENTIALS_FILE")
    if not identity_path:
        parser.error("set GOOGLE_DRIVE_CREDENTIALS_FILE before scanning")
    drive = GoogleDrive.connect(
        os.environ["GOOGLE_DRIVE_FOLDER_ID"],
        os.environ.get("GOOGLE_DRIVE_SHARED_DRIVE_ID"),
        Path(identity_path),
        os.environ.get("GOOGLE_DRIVE_AUTH", "service_account"),
    )
    spool = Path(os.environ.get("DRIVE_SPOOL_DIR", "data/drive-spool")).resolve()

    def scan():
        with connect_database() as connection:
            return collect(drive, SyncHistory(connection), spool)

    if args.once:
        result = scan()
        return int(bool(result["failed"] or result["changed_during_download"]))

    minutes = int(os.environ.get("DRIVE_SCAN_INTERVAL_MINUTES", "1440"))
    if minutes < 1:
        parser.error("DRIVE_SCAN_INTERVAL_MINUTES must be at least 1")
    scheduler = build_scheduler(scan, minutes)

    def stop(_signum, _frame):
        if scheduler.running:
            scheduler.shutdown(wait=True)

    signal.signal(signal.SIGTERM, stop)
    signal.signal(signal.SIGINT, stop)
    scheduler.start()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
