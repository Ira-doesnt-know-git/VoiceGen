import argparse
import json
import platform
import shutil
import subprocess
from dataclasses import dataclass
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import RLock
from time import monotonic
from uuid import UUID, uuid4

from .models import ROOT
from .storage import StoreError

BUILD_ROOT = ROOT / ".cache" / "native-audio"
BUNDLE = BUILD_ROOT / "VoiceGen Audio Recorder.app"
EXECUTABLE = Path("Contents/MacOS/VoiceGenAudioRecorder")
BUILD_COMMAND = "uv run --no-sync python -m voicegen.system_audio --build"
TERMINAL = {"ready", "failed"}


def build() -> Path:
    if platform.system() != "Darwin":
        raise RuntimeError("The system audio recorder builds on macOS.")
    source = Path(__file__).resolve().parent / "native"
    BUILD_ROOT.mkdir(parents=True, exist_ok=True)
    module_cache = BUILD_ROOT / "swift-modules"
    module_cache.mkdir(exist_ok=True)
    with TemporaryDirectory(dir=BUILD_ROOT) as directory:
        app = Path(directory) / BUNDLE.name
        binary = app / EXECUTABLE
        binary.parent.mkdir(parents=True)
        shutil.copyfile(source / "Info.plist", app / "Contents" / "Info.plist")
        subprocess.run([
            "/usr/bin/xcrun", "--sdk", "macosx", "swiftc", "-O", "-swift-version", "5",
            "-target", f"{platform.machine()}-apple-macos14.2", "-module-cache-path", str(module_cache),
            str(source / "SystemRecorder.swift"), "-o", str(binary),
        ], check=True, timeout=90)
        subprocess.run(["/usr/bin/codesign", "--sign", "-", str(app)], check=True, timeout=15)
        if BUNDLE.exists():
            shutil.rmtree(BUNDLE)
        app.replace(BUNDLE)
    return BUNDLE


@dataclass(frozen=True)
class Capture:
    id: str
    directory: Path
    started: float


class SystemAudio:
    def __init__(self, data_dir: Path, bundle: Path = BUNDLE) -> None:
        self.root = data_dir / "system-recordings"
        self.root.mkdir(exist_ok=True, mode=0o700)
        self.bundle = bundle
        self.current: Capture | None = None
        self.lock = RLock()
        for directory in self.root.iterdir():
            try:
                UUID(directory.name)
            except ValueError:
                continue
            if directory.is_dir() and not directory.is_symlink():
                shutil.rmtree(directory)

    def close(self) -> None:
        with self.lock:
            if self.current is not None:
                self.discard(self.current.id)

    def start(self) -> dict:
        if not (self.bundle / EXECUTABLE).is_file():
            raise StoreError(503, f"Build the native system audio recorder with: {BUILD_COMMAND}")
        with self.lock:
            if self.current is not None:
                if self.status(self.current.id)["status"] not in TERMINAL:
                    raise StoreError(409, "A system audio recording is already open.")
                self.discard(self.current.id)
            identifier = str(uuid4())
            capture = Capture(identifier, self.root / identifier, monotonic())
            capture.directory.mkdir(mode=0o700)
            self.current = capture
            try:
                subprocess.run(
                    ["/usr/bin/open", "-n", "-g", "-a", str(self.bundle), "--args", str(capture.directory)],
                    check=True, capture_output=True, timeout=8,
                )
            except (OSError, subprocess.SubprocessError) as error:
                self.discard(identifier)
                raise StoreError(502, "macOS could not launch VoiceGen Audio Recorder.") from error
            return self.status(identifier)

    def capture(self, identifier: str) -> Capture:
        if self.current is None or self.current.id != identifier:
            raise StoreError(404, "System audio recording not found.")
        return self.current

    def status(self, identifier: str) -> dict:
        with self.lock:
            capture = self.capture(identifier)
            path = capture.directory / "status.json"
            payload = json.loads(path.read_text()) if path.is_file() else {"status": "starting"}
            elapsed = monotonic() - capture.started
            if (payload["status"] == "starting" and elapsed > 60) or (
                payload["status"] == "recording" and elapsed > 125
            ):
                (capture.directory / "stop").touch()
                payload = {
                    "status": "failed",
                    "error": "VoiceGen Audio Recorder timed out. Check the macOS system-audio permission and retry.",
                }
            if payload["status"] == "ready":
                payload["audio_url"] = f"/api/v1/system-recordings/{identifier}/audio"
            return {"id": identifier, **payload}

    def stop(self, identifier: str) -> dict:
        with self.lock:
            capture = self.capture(identifier)
            (capture.directory / "stop").touch()
            return self.status(identifier)

    def audio(self, identifier: str) -> Path:
        with self.lock:
            capture = self.capture(identifier)
            path = capture.directory / "reference.wav"
            if self.status(identifier)["status"] != "ready" or not path.is_file():
                raise StoreError(409, "System audio is not ready yet.")
            return path

    def discard(self, identifier: str) -> None:
        with self.lock:
            capture = self.capture(identifier)
            # The helper exits when the session folder disappears.
            shutil.rmtree(capture.directory)
            self.current = None


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Build VoiceGen's macOS system audio recorder.")
    parser.add_argument("--build", action="store_true", required=True)
    parser.parse_args()
    print(build())
