"""Network access is isolated from inference's process-wide offline settings."""

import fcntl
import hashlib
import importlib.util
import os
import shutil
import signal
import subprocess
import sys
import threading
import time
from pathlib import Path, PurePosixPath
from urllib.parse import urlsplit

from .downloads import directory, disk_free, read_json, runtime_ready, write_json
from .models import DRAMA_PYTHON, DRAMA_REVISION, MODEL_REPOSITORIES, REQUIRED_FILES, ROOT


class DownloadError(Exception):
    pass


class Reporter:
    def __init__(self, path: Path):
        self.path = path
        self.state = read_json(path)
        self.last = 0
        self.started = time.monotonic()
        self.transferred = 0

    def update(self, *, force=False, **values):
        self.state.update(values)
        now = time.monotonic()
        if force or now - self.last >= 0.25:
            self.state["bytes_per_second"] = self.transferred / max(now - self.started, 0.001) if self.state.get("status") == "downloading" else 0
            write_json(self.path, self.state)
            self.last = now


def manifest(kind: str, path: Path) -> dict:
    cached = read_json(path)
    if cached:
        return cached
    from huggingface_hub import HfApi

    repo = MODEL_REPOSITORIES[kind]
    info = HfApi().model_info(repo, revision=DRAMA_REVISION if kind == "drama" else "main", files_metadata=True)
    files = []
    for item in info.siblings:
        name = PurePosixPath(item.rfilename)
        if name.is_absolute() or ".." in name.parts:
            raise DownloadError("The repository contains an invalid file path.")
        if name.suffix not in (".json", ".safetensors", ".txt", ".model", ".jinja", ".tiktoken", ".md") and not name.name.startswith(("LICENSE", "NOTICE")):
            continue
        if item.size is None:
            raise DownloadError("Hugging Face did not report the model size. Retry later.")
        sha = item.lfs.sha256 if item.lfs else None
        files.append({"name": str(name), "size": item.size, "sha256": sha, "etag": sha or item.blob_id})
    if not set(REQUIRED_FILES[kind]).issubset(item["name"] for item in files):
        raise DownloadError("This model revision is missing required files. Check the VoiceGen server log.")
    result = {"repository": repo, "revision": info.sha, "files": files}
    write_json(path, result)
    return result


def partial_path(target: Path, revision: str, item: dict) -> Path:
    return target / ".voicegen-downloads" / revision / (item["name"] + ".part")


def partial_bytes(target: Path, revision: str, item: dict) -> int:
    path = partial_path(target, revision, item)
    return min(item["size"], path.stat().st_size) if path.is_file() else 0


def complete(target: Path, item: dict) -> bool:
    path = target / item["name"]
    return path.is_file() and path.stat().st_size == item["size"]


def install_runtime(kind: str, reporter: Reporter) -> None:
    if runtime_ready(kind):
        return
    reporter.update(status="installing", current_file=None, force=True)
    uv = shutil.which("uv")
    if not uv:
        raise DownloadError("The local runtime installer (uv) is missing. Install uv, then retry.")
    environment = {**os.environ, "UV_CACHE_DIR": str(ROOT / ".cache/uv")}
    try:
        if kind == "drama":
            if not DRAMA_PYTHON.exists():
                runtime_dir = DRAMA_PYTHON.parent.parent
                runtime_dir.parent.mkdir(parents=True, exist_ok=True)
                subprocess.run([uv, "venv", "--python", sys.executable, str(runtime_dir)], check=True, env=environment)
            command = [uv, "pip", "install", "--python", str(DRAMA_PYTHON), "mlx-audio==0.6.5"]
        else:
            command = [uv, "sync", "--locked", "--extra", "mlx", "--extra", "suggestions", "--inexact"]
        subprocess.run(command, cwd=ROOT, check=True, env=environment)
    except subprocess.CalledProcessError as error:
        raise DownloadError("Runtime installation failed. Retry, or check the download log.") from error
    if not runtime_ready(kind):
        raise DownloadError("The runtime is still unavailable after installation. Check the download log.")


def download(kind: str, reporter: Reporter) -> None:
    if importlib.util.find_spec("huggingface_hub") is None:
        if disk_free(ROOT) < 1_000_000_000:
            raise DownloadError("At least 1 GB of free disk space is needed to install the download runtime.")
        install_runtime("base", reporter)
    from huggingface_hub import constants, get_hf_file_metadata, hf_hub_url
    from huggingface_hub.file_download import http_get
    from huggingface_hub.utils import build_hf_headers
    from tqdm.auto import tqdm

    # This process handles downloads only. Smaller chunks keep progress responsive
    # on slow links and bound the bytes lost from in-memory buffering on Cancel.
    constants.DOWNLOAD_CHUNK_SIZE = 256 * 1024

    target = directory(kind)
    data = manifest(kind, reporter.path.with_name("manifest.json"))
    files = data["files"]
    total = sum(item["size"] for item in files)
    amounts = {item["name"]: item["size"] if complete(target, item) else partial_bytes(target, data["revision"], item) for item in files}
    reporter.update(total_bytes=total, downloaded_bytes=sum(amounts.values()), status="preparing", force=True)
    remaining = total - sum(amounts.values())
    # Leave room for metadata and runtime installation without reserving the whole model twice.
    reserve = 1_000_000_000 if not runtime_ready(kind) else 256_000_000
    if remaining + reserve > disk_free(target):
        raise DownloadError(f"Not enough disk space. Need {remaining / 1e9:.2f} GB more for files plus {reserve / 1e9:.2f} GB free for setup.")
    install_runtime(kind, reporter)
    reporter.started = time.monotonic()

    for item in files:
        name = item["name"]
        if complete(target, item):
            continue
        reporter.update(status="downloading", current_file=name, force=True)

        class Progress(tqdm):
            def __init__(self, *args, **kwargs):
                self.received = kwargs.get("initial", 0)
                kwargs["disable"] = True
                super().__init__(*args, **kwargs)
                amounts[name] = self.received
                reporter.update(downloaded_bytes=sum(amounts.values()))

            def update(self, n=1):
                self.received += n
                amounts[name] = self.received
                reporter.transferred += n
                reporter.update(downloaded_bytes=sum(amounts.values()))

        # Recent Hub clients use unique temporary files and no longer resume between
        # processes. Keep our own stable partial, while using the Hub's HTTP retries,
        # signed-URL resolution, and Range handling for the transfer itself.
        path = partial_path(target, data["revision"], item)
        path.parent.mkdir(parents=True, exist_ok=True)
        if path.exists() and path.stat().st_size > item["size"]:
            path.unlink()
        url = hf_hub_url(data["repository"], name, revision=data["revision"])
        metadata = get_hf_file_metadata(url)
        if metadata.size != item["size"] or metadata.etag != item["etag"]:
            raise DownloadError(f"File metadata changed for {name}. The pinned download cannot be resumed safely.")
        headers = build_hf_headers()
        if urlsplit(metadata.location).netloc != urlsplit(url).netloc:
            headers.pop("authorization", None)
        with path.open("r+b" if path.exists() else "w+b") as output:
            output.seek(0, os.SEEK_END)
            http_get(metadata.location, output, resume_size=output.tell(), headers=headers,
                     expected_size=item["size"], displayed_filename=name, tqdm_class=Progress)
        reporter.update(status="verifying", force=True)
        if item["sha256"]:
            with path.open("rb") as source:
                digest = hashlib.file_digest(source, "sha256").hexdigest()
            if digest != item["sha256"]:
                path.unlink()
                raise DownloadError(f"Integrity check failed for {name}. Retry to download this file again.")
        if path.stat().st_size != item["size"]:
            raise DownloadError(f"Incomplete file: {name}. Retry to resume.")
        destination = target / name
        destination.parent.mkdir(parents=True, exist_ok=True)
        path.replace(destination)
        amounts[name] = item["size"]
        reporter.update(downloaded_bytes=sum(amounts.values()), force=True)
    reporter.update(status="ready", downloaded_bytes=total, current_file=None, error=None, force=True)


def main() -> None:
    kind, state_path, parent = sys.argv[1:]
    path = Path(state_path)
    # A hard server exit must not leave a second downloader writing the same files.
    def watch_parent():
        while os.getppid() == int(parent):
            time.sleep(0.5)
        os.killpg(os.getpgrp(), signal.SIGTERM)

    threading.Thread(target=watch_parent, daemon=True).start()
    with path.with_name("download.lock").open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            return
        reporter = Reporter(path)
        try:
            target_lock = directory(kind) / ".voicegen-downloads/download.lock"
            target_lock.parent.mkdir(parents=True, exist_ok=True)
            with target_lock.open("a") as model_lock:
                try:
                    fcntl.flock(model_lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
                except BlockingIOError as error:
                    raise DownloadError("This model is downloading in another VoiceGen instance. Wait, then retry.") from error
                download(kind, reporter)
        except Exception as error:
            import traceback
            traceback.print_exc()
            message = str(error) if isinstance(error, DownloadError) else "Download failed. Check your connection and retry to resume. Details are in the download log."
            reporter.update(status="error", error=message, current_file=None, force=True)


if __name__ == "__main__":
    main()
