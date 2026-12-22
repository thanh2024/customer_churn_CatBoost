import io
import json
import threading
import unittest
from urllib.parse import parse_qs, urlsplit

from googleapiclient.discovery import build
from googleapiclient.http import HttpMockSequence

from churn_mlops.data_collection.google_drive import GoogleDrive
from churn_mlops.data_collection.scheduler import build_scheduler


class RecordingHttp(HttpMockSequence):
    def __init__(self, responses):
        super().__init__(responses)
        self.requests = []

    def request(self, uri, method="GET", body=None, headers=None, **kwargs):
        self.requests.append(uri)
        return super().request(uri, method, body, headers, **kwargs)


class DriveClientTest(unittest.TestCase):
    def test_paginates_even_if_first_page_is_empty_and_downloads_by_id(self):
        file = {
            "id": "file-1", "name": "churn_features_2026-03.csv",
            "mimeType": "text/csv", "size": "4", "version": "9",
        }
        http = RecordingHttp([
            ({"status": "200"}, json.dumps({"nextPageToken": "next"}).encode()),
            ({"status": "200"}, json.dumps({"files": [file]}).encode()),
            ({"status": "200", "content-length": "4"}, b"x\n1\n"),
        ])
        service = build("drive", "v3", http=http, cache_discovery=False)
        drive = GoogleDrive(service, "folder-1", "shared-1")
        (snapshot,) = list(drive.list_files())
        self.assertEqual((snapshot.file_id, snapshot.size, snapshot.version), ("file-1", 4, "9"))
        with io.BytesIO() as output:
            drive.download(snapshot.file_id, output)
            self.assertEqual(output.getvalue(), b"x\n1\n")
        first, second, download = map(urlsplit, http.requests)
        query = parse_qs(first.query)
        self.assertEqual(query["q"], ["'folder-1' in parents and trashed = false"])
        self.assertEqual(query["driveId"], ["shared-1"])
        self.assertEqual(query["corpora"], ["drive"])
        self.assertEqual(parse_qs(second.query)["pageToken"], ["next"])
        self.assertTrue(download.path.endswith("/files/file-1"))
        self.assertEqual(parse_qs(download.query)["alt"], ["media"])

    def test_apscheduler_executes_startup_scan(self):
        ran = threading.Event()
        scheduler = build_scheduler(ran.set, 1440)
        (job,) = scheduler.get_jobs()
        self.assertEqual(job.trigger.interval.total_seconds(), 86400)
        self.assertEqual(job.max_instances, 1)
        self.assertTrue(job.coalesce)
        worker = threading.Thread(target=scheduler.start)
        worker.start()
        try:
            self.assertTrue(ran.wait(5))
        finally:
            scheduler.shutdown(wait=True)
            worker.join(timeout=5)
        self.assertFalse(worker.is_alive())

    def test_download_retries_transient_http_error(self):
        http = RecordingHttp([
            ({"status": "503"}, b"temporarily unavailable"),
            ({"status": "200", "content-length": "4"}, b"x\n1\n"),
        ])
        service = build("drive", "v3", http=http, cache_discovery=False)
        drive = GoogleDrive(service, "folder-1")
        with io.BytesIO() as output:
            drive.download("file-1", output)
            self.assertEqual(output.getvalue(), b"x\n1\n")
        self.assertEqual(len(http.requests), 2)


if __name__ == "__main__":
    unittest.main()
