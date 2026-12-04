import logging
import os
import re
from asyncio import get_running_loop
from concurrent.futures import ThreadPoolExecutor
from contextlib import asynccontextmanager
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Event
from time import perf_counter
from typing import Annotated
from uuid import UUID

from fastapi import APIRouter, FastAPI, Form, Request, Response, UploadFile
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from starlette.middleware.trustedhost import TrustedHostMiddleware

from .direction import with_default_gender
from .downloads import ModelDownloads
from .engine import DramaEngine, EngineError, WorkerEngine, check_reference_memory
from .isolation import DialogueIsolator
from .models import (
    DRAMA_REPOSITORY, ISOLATION_REPOSITORY, REPOSITORIES, ROOT, SUGGESTION_REPOSITORY,
    TRANSCRIPTION_REPOSITORY,
)
from .reference import WhisperTranscriber, read_isolation_reference, write_reference
from .schema import (
    DesignRequest, DownloadModel, Language, Mode, ModelInventory, ModelKind, SaveVoiceRequest, SpeechModel, SpeechRequest, Status, Suggestion,
    SuggestionRequest, SystemRecording, Take, Transcription, Voice,
)
from .storage import Library, StoreError
from .suggestions import SuggestionError, Writer
from .system_audio import SystemAudio

WEB = Path(__file__).resolve().parent / "web"
DATA = Path(os.environ.get("VOICEGEN_DATA_DIR", ROOT / ".data")).expanduser().resolve()
log = logging.getLogger(__name__)


def create_app(data_dir: Path = DATA, engine_factory=WorkerEngine, drama_factory=DramaEngine, downloads_factory=ModelDownloads) -> FastAPI:
    @asynccontextmanager
    async def lifespan(app: FastAPI):
        library = Library(data_dir)
        system_audio = None
        drama = None
        downloads = None
        try:
            app.state.library = library
            downloads = app.state.downloads = downloads_factory(data_dir)
            system_audio = SystemAudio(data_dir)
            app.state.system_audio = system_audio
            app.state.engine = engine_factory()
            app.state.jobs = {}
            drama = app.state.drama = drama_factory()
            app.state.writer = Writer()
            app.state.transcriber = WhisperTranscriber()
            app.state.isolator = DialogueIsolator()
            with (
                ThreadPoolExecutor(max_workers=1, thread_name_prefix="voicegen-mlx") as worker,
                ThreadPoolExecutor(max_workers=1, thread_name_prefix="voicegen-writer") as writer_worker,
            ):
                app.state.worker = worker
                app.state.writer_worker = writer_worker
                yield
        finally:
            try:
                if downloads is not None:
                    downloads.close()
                try:
                    if drama is not None:
                        drama.close()
                finally:
                    try:
                        if hasattr(app.state, "engine"):
                            app.state.engine.unload()
                    finally:
                        if system_audio is not None:
                            system_audio.close()
            finally:
                library.close()

    app = FastAPI(
        title="VoiceGen", version="1.0.0", lifespan=lifespan,
        docs_url=None, redoc_url=None, openapi_url="/api/v1/openapi.json",
    )
    app.add_middleware(TrustedHostMiddleware, allowed_hosts=["127.0.0.1", "localhost", "[::1]"])

    @app.middleware("http")
    async def check_browser_origin(request: Request, call_next):
        if request.method in ("POST", "DELETE"):
            origin = request.headers.get("origin")
            if origin is not None and origin != f"{request.url.scheme}://{request.url.netloc}":
                return JSONResponse({"detail": "VoiceGen only accepts changes from its own origin."}, status_code=403)
        return await call_next(request)

    @app.exception_handler(StoreError)
    async def store_error(_request: Request, error: StoreError):
        return JSONResponse({"detail": str(error)}, status_code=error.status)

    def run_take(take: dict, cancelled: Event) -> None:
        library = app.state.library
        identifier = take["id"]
        temporary = library.wav("takes", identifier).with_suffix(".part")
        try:
            started = perf_counter()
            with library.lock:
                if cancelled.is_set():
                    return
                library.start_take(identifier)
            references = []
            for voice_id in filter(None, (take["voice_id"], take["second_voice_id"])):
                voice = library.voice(voice_id)
                check_reference_memory(take["model"], voice["duration_seconds"])
                references.append((library.audio("voices", voice_id), voice["reference_text"]))
            if take["model"] == "drama-3":
                app.state.engine.unload()
                duration, peaks = app.state.drama.synthesize(take, references, temporary, cancelled=cancelled)
            else:
                app.state.drama.close()
                reference = references[0] if references else None
                duration, peaks = app.state.engine.synthesize(take, reference, temporary, cancelled=cancelled)
            with library.lock:
                if not cancelled.is_set():
                    library.finish_take(identifier, temporary, duration, perf_counter() - started, peaks)
        except (EngineError, StoreError) as error:
            with library.lock:
                if not cancelled.is_set():
                    library.fail_take(identifier, str(error))
        except Exception as error:
            with library.lock:
                if not cancelled.is_set():
                    log.exception("Generation failed for take %s", identifier)
                    library.fail_take(identifier, f"Generation failed ({type(error).__name__}). Check the VoiceGen server log.")
        finally:
            temporary.unlink(missing_ok=True)
            with library.lock:
                app.state.jobs.pop(identifier, None)

    def enqueue(mode: Mode, **fields) -> dict:
        library = app.state.library
        # Keep queue insertion and dispatch in the same order for concurrent callers.
        with library.lock:
            take = library.queue_take(mode, **fields)
            cancelled = app.state.jobs[take["id"]] = Event()
            try:
                app.state.worker.submit(run_take, take, cancelled)
            except RuntimeError:
                app.state.jobs.pop(take["id"], None)
                library.fail_take(take["id"], "VoiceGen is shutting down.")
                return library.take(take["id"])
        return take

    api = APIRouter(prefix="/api/v1")

    @api.get("/models", response_model=ModelInventory)
    def models():
        return app.state.downloads.inventory()

    @api.post("/models/{kind}/download", response_model=DownloadModel, status_code=202)
    def download_model(kind: ModelKind):
        return app.state.downloads.start(kind)

    @api.delete("/models/{kind}/download", response_model=DownloadModel)
    def cancel_download(kind: ModelKind):
        return app.state.downloads.cancel(kind)

    def require_model(model: SpeechModel, qwen_kind: str) -> None:
        if model == "drama-3":
            if not app.state.downloads.available("drama"):
                raise StoreError(503, "Open Models to download or finish setting up Drama-3.")
        elif not app.state.downloads.available(qwen_kind):
            name = "VoiceDesign" if qwen_kind == "design" else "Base"
            raise StoreError(
                503, f"Open Models to download or finish setting up {name}.",
            )

    @api.get("/status", response_model=Status)
    def status():
        return {
            "models": {
                kind: {"repository": repo, "installed": app.state.downloads.available(kind)}
                for kind, repo in REPOSITORIES.items()
            },
            "busy": app.state.library.busy(),
            "drama_model": {"repository": DRAMA_REPOSITORY, "installed": app.state.downloads.available("drama")},
            "suggestion_model": {
                "repository": SUGGESTION_REPOSITORY,
                "installed": app.state.downloads.available("suggest"),
            },
            "transcription_model": {
                "repository": TRANSCRIPTION_REPOSITORY,
                "installed": app.state.downloads.available("whisper"),
            },
            "isolation_model": {
                "repository": ISOLATION_REPOSITORY,
                "installed": app.state.downloads.available("isolate"),
            },
        }

    @api.post("/transcriptions", response_model=Transcription)
    async def transcribe(audio: UploadFile, language: Annotated[Language, Form()] = "auto"):
        if not app.state.downloads.available("whisper"):
            raise StoreError(503, "Open Models to download or finish setting up Whisper.")

        try:
            return await get_running_loop().run_in_executor(
                app.state.writer_worker, app.state.transcriber.transcribe, audio.file, language,
            )
        except StoreError:
            raise
        except Exception as error:
            log.exception("Whisper transcription failed")
            raise StoreError(502, "Whisper transcription failed. Check the VoiceGen server log.") from error

    @api.post(
        "/isolations", response_class=Response,
        responses={200: {"content": {"audio/wav": {"schema": {"type": "string", "format": "binary"}}}}},
    )
    async def isolate(audio: UploadFile) -> Response:
        if not app.state.downloads.available("isolate"):
            raise StoreError(503, "Open Models to download or finish setting up MossFormer2.")

        def run_isolation() -> bytes:
            data = read_isolation_reference(audio.file)
            return app.state.isolator.isolate(data)

        try:
            wav = await get_running_loop().run_in_executor(app.state.writer_worker, run_isolation)
        except StoreError:
            raise
        except Exception as error:
            log.exception("MossFormer2 isolation failed")
            raise StoreError(502, "Voice isolation failed. Check the VoiceGen server log.") from error
        return Response(wav, media_type="audio/wav", headers={"Cache-Control": "no-store"})

    @api.post("/system-recordings", status_code=202, response_model=SystemRecording)
    def start_system_recording():
        return app.state.system_audio.start()

    @api.get("/system-recordings/{recording_id}", response_model=SystemRecording)
    def get_system_recording(recording_id: UUID):
        return app.state.system_audio.status(str(recording_id))

    @api.post("/system-recordings/{recording_id}/stop", response_model=SystemRecording)
    def stop_system_recording(recording_id: UUID):
        return app.state.system_audio.stop(str(recording_id))

    @api.get("/system-recordings/{recording_id}/audio", response_class=FileResponse)
    def get_system_recording_audio(recording_id: UUID):
        return FileResponse(app.state.system_audio.audio(str(recording_id)), media_type="audio/wav")

    @api.delete("/system-recordings/{recording_id}", status_code=204)
    def discard_system_recording(recording_id: UUID):
        app.state.system_audio.discard(str(recording_id))
        return Response(status_code=204)

    @api.post("/suggestions", response_model=Suggestion)
    async def suggest(body: SuggestionRequest):
        if not app.state.downloads.available("suggest"):
            raise StoreError(503, "Open Models to download or finish setting up the writing model.")
        try:
            return await get_running_loop().run_in_executor(
                app.state.writer_worker, app.state.writer.suggest, body,
            )
        except SuggestionError as error:
            raise StoreError(502, str(error)) from error
        except Exception as error:
            log.exception("Writing suggestion failed")
            raise StoreError(502, "The local writing model failed. Check the VoiceGen server log.") from error

    @api.post("/designs", status_code=202, response_model=Take)
    def design(body: DesignRequest, response: Response):
        require_model(body.model, "design")
        if body.model == "drama-3" and ("<|" in body.text or "<|" in body.prompt):
            raise StoreError(422, "Use plain text and bracketed delivery cues for a Drama-3 audition.")
        take = enqueue(
            "design", prompt=with_default_gender(body.prompt, body.gender),
            text=body.text, language=body.language, model=body.model,
        )
        response.headers["Location"] = f"/api/v1/takes/{take['id']}"
        return take

    @api.post("/generations", status_code=202, response_model=Take)
    def generate(body: SpeechRequest, response: Response):
        require_model(body.model, "base")
        if body.model == "qwen3-tts" and body.second_voice_id:
            raise StoreError(422, "Choose Drama-3 to use a second voice.")
        if body.model == "drama-3":
            speakers = set(re.findall(r"<\|speaker:(\d+)\|>", body.text))
            allowed = {"0", "1"} if body.second_voice_id else {"0"}
            if speakers - allowed:
                raise StoreError(422, "Assign a saved voice to each speaker in your script.")
            if body.second_voice_id and "1" not in speakers:
                raise StoreError(422, "Mark the second voice’s lines with <|speaker:1|>.")
        take = enqueue("speech", **body.model_dump(mode="json"))
        response.headers["Location"] = f"/api/v1/takes/{take['id']}"
        return take

    @api.get("/takes", response_model=list[Take])
    def takes(mode: Mode | None = None):
        return app.state.library.list_takes(mode)

    @api.get("/takes/{take_id}", response_model=Take)
    def get_take(take_id: UUID):
        return app.state.library.take(str(take_id))

    @api.get("/takes/{take_id}/audio", response_class=FileResponse)
    def take_audio(take_id: UUID, download: bool = False):
        identifier = str(take_id)
        path = app.state.library.audio("takes", identifier)
        return FileResponse(
            path, media_type="audio/wav",
            filename=f"voicegen-{identifier[:8]}.wav" if download else None,
        )

    @api.delete("/takes/{take_id}", status_code=204)
    def discard_take(take_id: UUID):
        library = app.state.library
        identifier = str(take_id)
        with library.lock:
            take = library.take(identifier)
            cancelled = app.state.jobs.get(identifier)
            if cancelled is not None and take["status"] in ("queued", "running"):
                cancelled.set()
                engine = app.state.drama if take["model"] == "drama-3" else app.state.engine
                engine.cancel(cancelled)
            library.discard_take(identifier, allow_active=True)
        return Response(status_code=204)

    @api.get("/voices", response_model=list[Voice])
    def voices():
        return app.state.library.list_voices()

    @api.post("/voices", status_code=201, response_model=Voice)
    def save_voice(body: SaveVoiceRequest):
        return app.state.library.save_voice(str(body.take_id), body.name, body.transcript)

    @api.post("/voices/clone", status_code=201, response_model=Voice)
    def clone_voice(
        audio: UploadFile, name: Annotated[str, Form(min_length=1, max_length=80)],
        transcript: Annotated[str, Form(min_length=1)],
        language: Annotated[Language, Form()] = "auto",
    ):
        name, transcript = name.strip(), transcript.strip()
        if not name or not transcript:
            raise StoreError(422, "Enter a voice name and the reviewed transcript.")
        with TemporaryDirectory(prefix="voicegen-reference-") as temporary:
            path = Path(temporary) / "reference.wav"
            duration = write_reference(audio.file, path)
            return app.state.library.save_reference(name, transcript, language, duration, path)

    @api.get("/voices/{voice_id}", response_model=Voice)
    def get_voice(voice_id: UUID):
        return app.state.library.voice(str(voice_id))

    @api.get("/voices/{voice_id}/audio", response_class=FileResponse)
    def voice_audio(voice_id: UUID):
        path = app.state.library.audio("voices", str(voice_id))
        return FileResponse(path, media_type="audio/wav")

    @api.delete("/voices/{voice_id}", status_code=204)
    def delete_voice(voice_id: UUID):
        app.state.library.delete_voice(str(voice_id))
        return Response(status_code=204)

    app.include_router(api)
    app.mount("/assets", StaticFiles(directory=WEB), name="assets")

    @app.get("/", include_in_schema=False)
    def index():
        return FileResponse(WEB / "index.html")

    return app


app = create_app()
