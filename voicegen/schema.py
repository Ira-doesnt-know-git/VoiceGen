from typing import Annotated, Literal
from uuid import UUID

from pydantic import BaseModel, ConfigDict, Field, StringConstraints

Language = Literal[
    "auto", "chinese", "english", "french", "german", "italian",
    "japanese", "korean", "portuguese", "russian", "spanish",
]
Mode = Literal["design", "speech"]
SpeechModel = Literal["qwen3-tts", "drama-3"]
VoiceGender = Literal["male", "female", "neutral"]
TakeState = Literal["queued", "running", "ready", "failed"]
SuggestionTarget = Literal["description", "script"]
ModelKind = Literal["design", "base", "drama", "suggest", "whisper", "isolate"]


class DownloadModel(BaseModel):
    id: ModelKind
    name: str
    purpose: str
    repository: str
    status: Literal["missing", "ready", "setup-needed", "preparing", "downloading", "verifying", "installing", "cancelled", "interrupted", "error"]
    weights_installed: bool
    runtime_ready: bool
    total_bytes: int
    size_estimated: bool
    downloaded_bytes: int
    bytes_per_second: float
    current_file: str | None
    error: str | None
    free_bytes: int


class ModelInventory(BaseModel):
    models: list[DownloadModel]
    free_bytes: int


class RequestBody(BaseModel):
    model_config = ConfigDict(extra="forbid")


class DesignRequest(RequestBody):
    prompt: Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=1500)]
    text: Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=350)]
    language: Language = "auto"
    gender: VoiceGender | None = None
    model: SpeechModel = "qwen3-tts"


class SpeechRequest(RequestBody):
    voice_id: UUID
    second_voice_id: UUID | None = None
    text: Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=6000)]
    language: Language = "auto"
    model: SpeechModel = "qwen3-tts"


class SaveVoiceRequest(RequestBody):
    take_id: UUID
    name: Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=80)]
    transcript: Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=4000)] | None = None


class SuggestionRequest(RequestBody):
    target: SuggestionTarget
    source: Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=1600)]
    language: Language = "auto"
    gender: VoiceGender | None = None
    reference_text: Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=350)] | None = None


class Suggestion(BaseModel):
    text: str
    model: str


class Transcription(BaseModel):
    text: str
    language: Language


class SystemRecording(BaseModel):
    id: UUID
    status: Literal["starting", "recording", "ready", "failed"]
    error: str | None = None
    audio_url: str | None = None


class Take(BaseModel):
    id: UUID
    mode: Mode
    model: SpeechModel
    status: TakeState
    text: str
    language: Language
    prompt: str | None
    voice_id: UUID | None
    voice_name: str | None
    second_voice_id: UUID | None = None
    second_voice_name: str | None = None
    created_at: str
    duration_seconds: float | None
    generation_seconds: float | None
    waveform: list[float] | None
    error: str | None
    audio_url: str | None = None


class Voice(BaseModel):
    id: UUID
    name: str
    prompt: str
    reference_text: str
    language: Language
    created_at: str
    duration_seconds: float
    audio_url: str


class ModelStatus(BaseModel):
    repository: str
    installed: bool


class Status(BaseModel):
    models: dict[str, ModelStatus]
    busy: bool
    drama_model: ModelStatus
    suggestion_model: ModelStatus
    transcription_model: ModelStatus
    isolation_model: ModelStatus
