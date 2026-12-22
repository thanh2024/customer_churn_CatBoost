"""Incremental collection of monthly feature and label CSVs into a local spool."""

from collections import Counter
from datetime import date
import hashlib
import logging
import os
from pathlib import Path
import re
from tempfile import NamedTemporaryFile
from typing import BinaryIO
from uuid import UUID, uuid4

from google.auth.exceptions import GoogleAuthError
from googleapiclient.errors import Error as GoogleAPIError, HttpError
from httplib2 import HttpLib2Error

from churn_mlops.data_collection.google_drive import DriveFile, GoogleDrive
from churn_mlops.storage.metadata import StoredVersion, SyncHistory

LOGGER = logging.getLogger(__name__)
_MONTHLY_NAME = re.compile(r"churn_(features|labels)_(\d{4})-(0[1-9]|1[0-2])\.csv")
_REMOTE_ERRORS = (GoogleAPIError, GoogleAuthError, HttpLib2Error, OSError, RuntimeError)


class ChangedDuringDownload(ValueError):
    """The downloaded bytes cannot be attributed to the discovered Drive version."""


def _failure(error: Exception) -> str:
    if isinstance(error, HttpError):
        return f"Google Drive HTTP {error.resp.status}"
    if isinstance(error, ChangedDuringDownload):
        return str(error)
    return type(error).__name__


def _month(file: DriveFile) -> tuple[str, date] | None:
    match = _MONTHLY_NAME.fullmatch(file.name)
    if file.trashed or file.mime_type.startswith("application/vnd.google-apps.") or not match:
        return None
    kind, year, month = match.groups()
    if year == "0000":
        return None
    return kind, date(int(year), int(month), 1)


def _same_content(file: DriveFile, version: StoredVersion) -> bool:
    if file.size is not None and file.size != version.size:
        return False
    if file.sha256:
        return file.sha256 == version.checksum
    if file.md5:
        return file.md5 == version.md5
    return file.version is not None and file.version == version.drive_version


def _digests(stream: BinaryIO) -> tuple[str, str, int]:
    sha256 = hashlib.sha256()
    md5 = hashlib.md5(usedforsecurity=False)
    size = 0
    stream.seek(0)
    while chunk := stream.read(1024 * 1024):
        sha256.update(chunk)
        md5.update(chunk)
        size += len(chunk)
    return sha256.hexdigest(), md5.hexdigest(), size


def _stage(drive: GoogleDrive, file: DriveFile, directory: Path) -> tuple[Path, str, str, int]:
    directory.mkdir(parents=True, exist_ok=True, mode=0o700)
    temporary = None
    try:
        with NamedTemporaryFile(dir=directory, prefix=".download-", delete=False) as stream:
            temporary = Path(stream.name)
            drive.download(file.file_id, stream)
            sha256, md5, size = _digests(stream)
            if (
                (file.sha256 and file.sha256 != sha256)
                or (file.md5 and file.md5 != md5)
                or (file.size is not None and file.size != size)
            ):
                raise ChangedDuringDownload("downloaded bytes do not match Drive metadata")
            current = drive.metadata(file.file_id)
            if current != file or drive.folder_id not in current.parents:
                raise ChangedDuringDownload("Drive metadata changed during download")
            os.fsync(stream.fileno())
        final_path = directory / f"{sha256}.csv"
        os.replace(temporary, final_path)
        return final_path, sha256, md5, size
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)


def _sync_file(drive: GoogleDrive, history: SyncHistory, spool: Path,
               scan_id: UUID, file: DriveFile, kind: str, period: date) -> str:
    attempt = history.begin(scan_id, drive.folder_id, file, kind, period)
    for version in history.versions(file.file_id, kind, period):
        existing = spool / version.staged_path
        if (
            _same_content(file, version)
            and existing.is_file()
            and existing.stat().st_size == version.size
        ):
            history.finish(attempt, "unchanged", version.batch_id)
            return "unchanged"

    file_key = hashlib.sha256(file.file_id.encode("utf-8")).hexdigest()
    directory = spool / kind / period.isoformat()[:7] / file_key
    try:
        path, sha256, md5, size = _stage(drive, file, directory)
    except ChangedDuringDownload as error:
        history.finish(attempt, "changed_during_download", error=_failure(error))
        LOGGER.warning("Drive file %s changed while downloading", file.file_id)
        return "changed_during_download"
    except _REMOTE_ERRORS as error:
        history.finish(attempt, "failed", error=_failure(error))
        LOGGER.warning("Drive file %s failed: %s", file.file_id, _failure(error))
        return "failed"

    history.record_download(
        attempt, file, kind, period, sha256, md5, size, path.relative_to(spool).as_posix()
    )
    return "downloaded"


def collect(drive: GoogleDrive, history: SyncHistory, spool: Path) -> Counter[str]:
    """Collect eligible snapshots under a lock held by the database connection."""
    results: Counter[str] = Counter()
    if not history.try_lock():
        LOGGER.info("A Drive scan is already running")
        return results

    history.recover_interrupted()
    scan_id = uuid4()
    files = iter(drive.list_files())
    while True:
        try:
            file = next(files)
        except StopIteration:
            break
        except _REMOTE_ERRORS as error:
            attempt = history.begin(scan_id, drive.folder_id)
            history.finish(attempt, "failed", error=_failure(error))
            LOGGER.warning("Drive listing failed: %s", _failure(error))
            results["failed"] += 1
            break
        monthly = _month(file)
        if monthly is None:
            results["ignored"] += 1
            continue
        kind, period = monthly
        status = _sync_file(drive, history, spool, scan_id, file, kind, period)
        results[status] += 1
    LOGGER.info("Drive scan %s finished: %s", scan_id, dict(results))
    return results
