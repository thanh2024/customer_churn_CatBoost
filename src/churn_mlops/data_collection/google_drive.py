"""Read monthly snapshot candidates using Google Drive API v3."""

from collections.abc import Iterator
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
import re
from typing import BinaryIO

from google.oauth2 import credentials, service_account
from google_auth_httplib2 import AuthorizedHttp
from googleapiclient.discovery import build
from googleapiclient.http import MediaIoBaseDownload
import httplib2

_SCOPE = "https://www.googleapis.com/auth/drive.readonly"
_FIELDS = (
    "id,name,mimeType,size,createdTime,modifiedTime,version,"
    "md5Checksum,sha256Checksum,parents,trashed"
)
_ID = re.compile(r"[A-Za-z0-9_-]+")
_RETRIES = 3


@dataclass(frozen=True)
class DriveFile:
    file_id: str
    name: str
    mime_type: str
    size: int | None = None
    created_at: datetime | None = None
    modified_at: datetime | None = None
    version: str | None = None
    md5: str | None = None
    sha256: str | None = None
    parents: tuple[str, ...] = ()
    trashed: bool = False

    @classmethod
    def from_response(cls, item: dict) -> "DriveFile":
        return cls(
            file_id=item["id"],
            name=item["name"],
            mime_type=item["mimeType"],
            size=int(item["size"]) if "size" in item else None,
            created_at=datetime.fromisoformat(item["createdTime"]) if "createdTime" in item else None,
            modified_at=datetime.fromisoformat(item["modifiedTime"]) if "modifiedTime" in item else None,
            version=item.get("version"),
            md5=item.get("md5Checksum"),
            sha256=item.get("sha256Checksum"),
            parents=tuple(item.get("parents", ())),
            trashed=item.get("trashed", False),
        )


class GoogleDrive:
    def __init__(self, service, folder_id: str, shared_drive_id: str | None = None):
        if not _ID.fullmatch(folder_id):
            raise ValueError("GOOGLE_DRIVE_FOLDER_ID must be a Drive folder ID")
        if shared_drive_id and not _ID.fullmatch(shared_drive_id):
            raise ValueError("GOOGLE_DRIVE_SHARED_DRIVE_ID must be a Drive ID")
        self._files = service.files()
        self.folder_id = folder_id
        self._shared_drive_id = shared_drive_id

    @classmethod
    def connect(cls, folder_id: str, shared_drive_id: str | None, path: Path, auth: str):
        if auth == "service_account":
            identity = service_account.Credentials.from_service_account_file(
                str(path), scopes=[_SCOPE]
            )
        elif auth == "oauth":
            identity = credentials.Credentials.from_authorized_user_file(
                str(path), scopes=[_SCOPE]
            )
        else:
            raise ValueError("GOOGLE_DRIVE_AUTH must be service_account or oauth")
        http = AuthorizedHttp(identity, http=httplib2.Http(timeout=60))
        service = build("drive", "v3", http=http, cache_discovery=False)
        return cls(service, folder_id, shared_drive_id)

    def list_files(self) -> Iterator[DriveFile]:
        params = {
            "q": f"'{self.folder_id}' in parents and trashed = false",
            "fields": f"nextPageToken,incompleteSearch,files({_FIELDS})",
            "pageSize": 1000,
            "supportsAllDrives": True,
            "includeItemsFromAllDrives": True,
        }
        if self._shared_drive_id:
            params.update(corpora="drive", driveId=self._shared_drive_id)
        while True:
            page = self._files.list(**params).execute(num_retries=_RETRIES)
            if page.get("incompleteSearch"):
                raise RuntimeError("Drive returned an incomplete folder listing")
            for item in page.get("files", ()):
                yield DriveFile.from_response(item)
            token = page.get("nextPageToken")
            if not token:
                break
            params["pageToken"] = token

    def metadata(self, file_id: str) -> DriveFile:
        item = self._files.get(
            fileId=file_id, fields=_FIELDS, supportsAllDrives=True,
        ).execute(num_retries=_RETRIES)
        return DriveFile.from_response(item)

    def download(self, file_id: str, output: BinaryIO) -> None:
        request = self._files.get_media(fileId=file_id, supportsAllDrives=True)
        download = MediaIoBaseDownload(output, request, chunksize=4 * 1024 * 1024)
        done = False
        while not done:
            _, done = download.next_chunk(num_retries=_RETRIES)
