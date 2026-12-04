"""Exercise real Hub HTTP transfers without downloading model weights."""

import hashlib
import os
import threading
import time
import unittest
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from fastapi.testclient import TestClient

from voicegen import downloads
from voicegen.app import create_app
from voicegen.download_worker import DownloadError, Reporter, download, partial_path
from voicegen.models import MODEL_REPOSITORIES, REQUIRED_FILES
from voicegen.storage import StoreError

REVISION = "a" * 40


class SilentEngine:
    def close(self):
        pass

    def unload(self):
        pass


class DownloadsTest(unittest.TestCase):
    def setUp(self):
        self.temporary = TemporaryDirectory()
        self.root = Path(self.temporary.name)
        self.target = self.root / "models" / MODEL_REPOSITORIES["design"].split("/")[-1]
        self.data = self.root / "data"
        self.ranges = []
        self.fail_requests = False
        self.ignore_range = False
        self.chunk_delay = 0.012
        self.files = {name: b"{}" for name in REQUIRED_FILES["design"]}
        self.files["model.safetensors"] = b"VoiceGen transfer test\n" * 1_200_000
        owner = self

        class Handler(BaseHTTPRequestHandler):
            def do_HEAD(self):
                self.serve(head=True)

            def do_GET(self):
                self.serve(head=False)

            def serve(self, head):
                if owner.fail_requests:
                    self.send_error(403)
                    return
                name = self.path.split(f"/resolve/{REVISION}/", 1)[-1]
                if name not in owner.files:
                    self.send_error(404)
                    return
                content = owner.files[name]
                requested = self.headers.get("Range")
                offset = int(requested.split("=")[-1].split("-")[0]) if requested else 0
                if requested and not head:
                    owner.ranges.append(offset)
                if owner.ignore_range:
                    offset = 0
                self.send_response(206 if offset else 200)
                self.send_header("Content-Length", str(len(content) - offset))
                self.send_header("ETag", '"' + hashlib.sha256(content).hexdigest() + '"')
                self.send_header("X-Repo-Commit", REVISION)
                self.send_header("Accept-Ranges", "bytes")
                if offset:
                    self.send_header("Content-Range", f"bytes {offset}-{len(content)-1}/{len(content)}")
                self.end_headers()
                if not head:
                    try:
                        for start in range(offset, len(content), 256 * 1024):
                            self.wfile.write(content[start:start + 256 * 1024])
                            self.wfile.flush()
                            time.sleep(owner.chunk_delay)
                    except (BrokenPipeError, ConnectionResetError):
                        pass

            def log_message(self, *_args):
                pass

        self.server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        threading.Thread(target=self.server.serve_forever, daemon=True).start()
        self.environment = patch.dict(os.environ, {
            "VOICEGEN_MODEL_DIR": str(self.root / "models"),
            "HF_ENDPOINT": f"http://127.0.0.1:{self.server.server_port}",
            "HF_HUB_DISABLE_IMPLICIT_TOKEN": "1", "HF_HOME": str(self.root / "hf"),
        })
        self.environment.start()
        self.directory_patch = patch.object(downloads, "directory", lambda kind: self.target if kind == "design" else self.root / kind)
        self.directory_patch.start()
        self.runtime_patch = patch.object(downloads, "runtime_ready", return_value=True)
        self.runtime_patch.start()
        self.manager = downloads.ModelDownloads(self.data)
        self.manifest = {
            "repository": "test/fixture", "revision": REVISION,
            "files": [{"name": name, "size": len(content), "etag": hashlib.sha256(content).hexdigest(),
                       "sha256": hashlib.sha256(content).hexdigest()} for name, content in self.files.items()],
        }
        downloads.write_json(self.manager._path("design").with_name("manifest.json"), self.manifest)

    def tearDown(self):
        self.manager.close()
        self.runtime_patch.stop()
        self.directory_patch.stop()
        self.environment.stop()
        self.server.shutdown()
        self.server.server_close()
        self.temporary.cleanup()

    def item(self):
        return self.manager.inventory()["models"][0]

    def wait_for(self, predicate, timeout=20):
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline:
            item = self.item()
            if predicate(item):
                return item
            if item["status"] == "error":
                self.fail(f"Unexpected download error: {self.manager._path('design').with_name('download.log').read_text()}")
            time.sleep(0.04)
        self.fail(f"Timed out: {self.item()}")

    def assert_final_files(self):
        for name, expected in self.files.items():
            self.assertEqual((self.target / name).read_bytes(), expected)

    def test_cancel_restart_and_resume_uses_http_range(self):
        self.manager.start("design")
        downloading = self.wait_for(lambda item: item["downloaded_bytes"] > 1_000_000 and item["status"] == "downloading")
        self.assertGreater(downloading["bytes_per_second"], 0)
        with self.assertRaises(StoreError):
            self.manager.start("base")
        self.assertEqual(self.manager.cancel("design")["status"], "cancelled")
        self.assertTrue(list(self.target.rglob("*.part")))
        self.manager.close()
        self.manager = downloads.ModelDownloads(self.data)
        self.assertEqual(self.item()["status"], "cancelled")
        self.manager.start("design")
        ready = self.wait_for(lambda item: item["status"] == "ready")
        self.assertEqual(ready["downloaded_bytes"], ready["total_bytes"])
        self.assertTrue(any(offset > 0 for offset in self.ranges))
        self.assert_final_files()
        # Already installed must not start another subprocess or contact the Hub.
        with patch.object(downloads.subprocess, "Popen", side_effect=AssertionError("Unexpected download")):
            self.assertEqual(self.manager.start("design")["status"], "ready")

    def test_server_ignoring_range_restarts_file_without_corruption(self):
        self.manager.start("design")
        self.wait_for(lambda item: item["downloaded_bytes"] > 1_000_000 and item["status"] == "downloading")
        self.manager.cancel("design")
        self.ignore_range = True
        self.manager.start("design")
        self.wait_for(lambda item: item["status"] == "ready")
        self.assertTrue(self.ranges)
        self.assert_final_files()

    def test_failure_retry_and_shutdown_resume(self):
        self.fail_requests = True
        self.manager.start("design")
        deadline = time.monotonic() + 15
        while self.item()["status"] != "error" and time.monotonic() < deadline:
            time.sleep(0.05)
        self.assertEqual(self.item()["status"], "error")
        self.assertFalse(self.manager.available("design"))
        self.fail_requests = False
        self.manager.start("design")
        self.wait_for(lambda item: item["downloaded_bytes"] > 1_000_000 and item["status"] == "downloading")
        self.manager.close()
        self.manager = downloads.ModelDownloads(self.data)
        self.assertEqual(self.item()["status"], "interrupted")
        self.manager.start("design")
        self.wait_for(lambda item: item["status"] == "ready")
        self.assert_final_files()

    def test_disk_space_rejected_before_fetching_files(self):
        path = self.manager._path("design")
        with patch("voicegen.download_worker.directory", return_value=self.target), \
             patch("voicegen.download_worker.disk_free", return_value=1), \
             patch("voicegen.download_worker.runtime_ready", return_value=True):
            with self.assertRaisesRegex(DownloadError, "Not enough disk space"):
                download("design", Reporter(path))
        self.assertFalse(self.target.exists())

    def test_corrupted_partial_is_rejected_then_retry_repairs_it(self):
        item = next(item for item in self.manifest["files"] if item["name"] == "model.safetensors")
        path = partial_path(self.target, REVISION, item)
        path.parent.mkdir(parents=True)
        path.write_bytes(b"!" * item["size"])
        self.manager.start("design")
        deadline = time.monotonic() + 15
        while self.item()["status"] != "error" and time.monotonic() < deadline:
            time.sleep(0.05)
        self.assertIn("Integrity check failed", self.item()["error"])
        self.assertFalse(path.exists())
        self.assertFalse((self.target / item["name"]).exists())
        self.manager.start("design")
        self.wait_for(lambda item: item["status"] == "ready")
        self.assert_final_files()

    def test_weights_without_runtime_are_not_ready(self):
        for name, content in self.files.items():
            path = self.target / name
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(content)
        self.manager.runtimes["design"] = False
        self.assertEqual(self.item()["status"], "setup-needed")
        self.assertFalse(self.manager.available("design"))

    def test_api_download_cancel_and_unknown_model(self):
        with TestClient(create_app(
            self.root / "library", engine_factory=SilentEngine, drama_factory=SilentEngine,
            downloads_factory=lambda _path: self.manager,
        ), base_url="http://127.0.0.1") as client:
            self.assertEqual(len(client.get("/api/v1/models").json()["models"]), 6)
            response = client.post("/api/v1/models/design/download")
            self.assertEqual(response.status_code, 202)
            self.assertEqual(response.json()["id"], "design")
            self.assertEqual(client.post("/api/v1/models/base/download").status_code, 409)
            self.assertEqual(client.delete("/api/v1/models/design/download").json()["status"], "cancelled")
            self.assertEqual(client.post("/api/v1/models/unknown/download").status_code, 422)
            self.assertEqual(client.post("/api/v1/models/design/download", headers={"origin": "https://elsewhere.test"}).status_code, 403)


if __name__ == "__main__":
    unittest.main()
