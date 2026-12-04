"""Local model inventory and one resumable, independently cancellable download."""

import importlib.metadata
import importlib.util
import json
import os
import shutil
import signal
import subprocess
import sys
from pathlib import Path
from threading import RLock

from .models import (
    DRAMA_MODEL, DRAMA_PYTHON, DRAMA_REPOSITORY, MODEL_DIR, MODEL_REPOSITORIES,
    REQUIRED_FILES, ROOT, model_path,
)
from .storage import StoreError

ACTIVE = frozenset(("preparing", "downloading", "verifying", "installing"))
CATALOG = {
    "design": ("Qwen3-TTS VoiceDesign", "Create new voices from a description.", 3_080_000_000),
    "base": ("Qwen3-TTS Base", "Clone voices and generate audio from saved voices.", 3_100_000_000),
    "drama": ("Drama-3 · 4-bit", "Expressive voice creation, cloning, and multi-speaker audio.", 23_760_000_000),
    "suggest": ("Qwen3.5 4B · 4-bit", "Writing suggestions for voice descriptions and scripts.", 3_060_000_000),
    "whisper": ("Whisper large-v3-turbo", "Transcribe reference audio for voice cloning.", 868_000_000),
    "isolate": ("MossFormer2 SE", "Isolate speech from background sound.", 221_000_000),
}
DRAMA_REVISION = "2b0c8028998533972e77359cce56b8bf1c5d6d4a"


def directory(kind: str) -> Path:
    return DRAMA_MODEL if kind == "drama" else model_path(kind)


def read_json(path: Path) -> dict:
    try:
        return json.loads(path.read_text())
    except (OSError, ValueError):
        return {}


def write_json(path: Path, value: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(value))
    temporary.replace(path)


def disk_free(path: Path) -> int:
    while not path.exists():
        path = path.parent
    return shutil.disk_usage(path).free


def runtime_ready(kind: str) -> bool:
    if kind == "drama":
        if not os.access(DRAMA_PYTHON, os.X_OK):
            return False
        try:
            result = subprocess.run(
                [str(DRAMA_PYTHON), "-I", "-c", "import importlib.metadata as m; import importlib.util as u; "
                 "assert m.version('mlx-audio') == '0.6.5'; "
                 "assert all(u.find_spec(n) for n in ('mlx', 'mlx_audio', 'numpy'))"],
                stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, timeout=15,
            )
            return result.returncode == 0
        except (OSError, subprocess.TimeoutExpired):
            return False
    try:
        packages = ("mlx", "mlx_audio", "numpy", "huggingface_hub")
        if kind == "suggest":
            packages += ("mlx_lm",)
        version = importlib.metadata.version("mlx-audio").split(".")
        return all(importlib.util.find_spec(name) for name in packages) and tuple(map(int, version[:2])) < (0, 6)
    except (ImportError, ValueError, importlib.metadata.PackageNotFoundError):
        return False


class ModelDownloads:
    def __init__(self, data_dir: Path):
        self.root = data_dir / "model-downloads"
        self.lock = RLock()
        self.process: subprocess.Popen | None = None
        self.kind: str | None = None
        self.runtimes = {kind: runtime_ready(kind) for kind in CATALOG}
        self.closed = False
        for kind in CATALOG:
            state = self._read(kind)
            if state.get("status") in ACTIVE:
                self._write(kind, {**state, "status": "interrupted", "bytes_per_second": 0})

    def _path(self, kind: str) -> Path:
        return self.root / kind / "state.json"

    def _read(self, kind: str) -> dict:
        return read_json(self._path(kind))

    def _write(self, kind: str, state: dict) -> None:
        write_json(self._path(kind), state)

    def _reap(self) -> None:
        if self.process is None or self.process.poll() is None:
            return
        kind = self.kind
        state = self._read(kind)
        if state.get("status") in ACTIVE:
            state.update(status="error", error="Download stopped unexpectedly. Retry to resume.", bytes_per_second=0)
            self._write(kind, state)
        self.runtimes[kind] = runtime_ready(kind)
        self.process = self.kind = None

    def _item(self, kind: str) -> dict:
        state = self._read(kind)
        target = directory(kind)
        weights = all((target / name).is_file() and (target / name).stat().st_size > 0 for name in REQUIRED_FILES[kind])
        runtime = self.runtimes[kind]
        status = state.get("status", "missing")
        if status not in ACTIVE and status != "error":
            if weights and runtime:
                status = "ready"
            elif weights:
                status = "setup-needed"
            elif status == "ready":
                status = "missing"
        name, purpose, estimate = CATALOG[kind]
        return {
            "id": kind, "name": name, "purpose": purpose,
            "repository": DRAMA_REPOSITORY if kind == "drama" else MODEL_REPOSITORIES[kind],
            "status": status, "weights_installed": weights, "runtime_ready": runtime,
            "total_bytes": state.get("total_bytes", estimate), "size_estimated": "total_bytes" not in state,
            "downloaded_bytes": state.get("downloaded_bytes", 0) if status != "ready" else state.get("total_bytes", estimate),
            "bytes_per_second": state.get("bytes_per_second", 0) if status in ACTIVE else 0,
            "current_file": state.get("current_file"), "error": state.get("error") if status == "error" else None,
            "free_bytes": disk_free(target),
        }

    def inventory(self) -> dict:
        with self.lock:
            self._reap()
            return {"models": [self._item(kind) for kind in CATALOG], "free_bytes": disk_free(MODEL_DIR)}

    def available(self, kind: str) -> bool:
        with self.lock:
            self._reap()
            return self._item(kind)["status"] == "ready"

    def start(self, kind: str) -> dict:
        with self.lock:
            self._validate(kind)
            self._reap()
            if self.closed:
                raise StoreError(503, "VoiceGen is shutting down.")
            # A worker can publish its final error just before exiting. Retry must
            # start a new transfer even when clicked in that small interval.
            if self.process is not None and self._read(self.kind).get("status") not in ACTIVE:
                self._stop("interrupted")
            if self.process is not None:
                if self.kind == kind:
                    return self._item(kind)
                raise StoreError(409, "Another model is downloading. Cancel it or wait for it to finish.")
            if self.available(kind):
                return self._item(kind)
            state = {**self._read(kind), "status": "preparing", "error": None, "bytes_per_second": 0}
            self._write(kind, state)
            environment = {**os.environ, "HF_HUB_OFFLINE": "0", "HF_HUB_DISABLE_TELEMETRY": "1",
                           "HF_HUB_DISABLE_XET": "1", "HF_HUB_DOWNLOAD_TIMEOUT": "20"}
            try:
                with self._path(kind).with_name("download.log").open("ab") as output:
                    self.process = subprocess.Popen(
                        [sys.executable, "-m", "voicegen.download_worker", kind, str(self._path(kind)), str(os.getpid())],
                        cwd=ROOT, env=environment, stdin=subprocess.DEVNULL, stdout=output, stderr=output,
                        start_new_session=True,
                    )
                self.kind = kind
            except OSError as error:
                self._write(kind, {**state, "status": "error", "error": "Could not start the download. Check the server log."})
                raise StoreError(503, "Could not start the model download.") from error
            return self._item(kind)

    def _stop(self, status: str) -> None:
        process, kind = self.process, self.kind
        if process is None:
            return
        if process.poll() is not None:
            self._reap()
            return
        try:
            os.killpg(process.pid, signal.SIGTERM)
            process.wait(timeout=3)
        except subprocess.TimeoutExpired:
            os.killpg(process.pid, signal.SIGKILL)
            process.wait(timeout=3)
        except ProcessLookupError:
            pass
        except PermissionError:
            if process.poll() is None:
                raise
        state = self._read(kind)
        if state.get("status") != "ready":
            self._write(kind, {**state, "status": status, "bytes_per_second": 0, "error": None})
        self.process = self.kind = None

    def cancel(self, kind: str) -> dict:
        with self.lock:
            self._validate(kind)
            self._reap()
            if self.kind == kind:
                self._stop("cancelled")
            return self._item(kind)

    def close(self) -> None:
        with self.lock:
            self.closed = True
            self._stop("interrupted")

    @staticmethod
    def _validate(kind: str) -> None:
        if kind not in CATALOG:
            raise StoreError(404, "Unknown model.")
