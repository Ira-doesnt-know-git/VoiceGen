import io
import os
import wave
from contextlib import closing
from itertools import chain
from pathlib import Path
from typing import BinaryIO

import miniaudio

from .models import MODEL_LOAD_LOCK, model_path
from .schema import Language
from .storage import StoreError

MIN_SECONDS = 1
ISOLATION_MAX_BYTES = 48 * 1024 * 1024
ISOLATION_MAX_SECONDS = 60
LANGUAGE_CODES = {
    "chinese": "zh", "english": "en", "french": "fr", "german": "de", "italian": "it",
    "japanese": "ja", "korean": "ko", "portuguese": "pt", "russian": "ru", "spanish": "es",
}


def read_isolation_reference(audio: BinaryIO) -> bytes:
    data = audio.read(ISOLATION_MAX_BYTES + 1)
    if len(data) > ISOLATION_MAX_BYTES:
        raise StoreError(413, "Voice isolation accepts WAV files up to 48 MiB.")
    try:
        info = miniaudio.wav_get_info(data)
    except miniaudio.DecodeError as error:
        raise StoreError(422, "Choose a readable WAV file or record a new sample.") from error
    if not MIN_SECONDS <= info.duration <= ISOLATION_MAX_SECONDS:
        raise StoreError(422, "Voice isolation accepts clips between 1 and 60 seconds.")
    return data


def decode_reference(data: bytes, sample_rate: int) -> miniaudio.DecodedSoundFile:
    try:
        sound = miniaudio.decode(data, nchannels=1, sample_rate=sample_rate)
    except miniaudio.DecodeError as error:
        raise StoreError(422, "The WAV could not be decoded.") from error
    if not MIN_SECONDS * sample_rate <= sound.num_frames <= ISOLATION_MAX_SECONDS * sample_rate:
        raise StoreError(422, "Voice isolation accepts clips between 1 and 60 seconds.")
    if not any(sound.samples):
        raise StoreError(422, "The sample is silent. Check the recording source and try again.")
    return sound


def pcm_wav(samples: bytes, sample_rate: int) -> bytes:
    with io.BytesIO() as output:
        with wave.open(output, "wb") as wav:
            wav.setnchannels(1)
            wav.setsampwidth(2)
            wav.setframerate(sample_rate)
            wav.writeframes(samples)
        return output.getvalue()


class WavSource(miniaudio.StreamableSource):
    def __init__(self, audio: BinaryIO) -> None:
        self.audio = audio

    def read(self, num_bytes: int) -> bytes:
        return self.audio.read(num_bytes)

    def seek(self, offset: int, origin: miniaudio.SeekOrigin) -> bool:
        self.audio.seek(offset, origin.value)
        return True


def reference_chunks(audio: BinaryIO, sample_rate: int, frames_per_chunk: int):
    audio.seek(0)
    header = audio.read(12)
    audio.seek(0)
    if header[:4] not in (b"RIFF", b"RF64", b"RIFX") or header[8:12] != b"WAVE":
        raise StoreError(422, "Choose a readable WAV file or record a new sample.")
    try:
        chunks = miniaudio.stream_any(
            WavSource(audio), source_format=miniaudio.FileFormat.WAV, nchannels=1,
            sample_rate=sample_rate, frames_to_read=frames_per_chunk,
        )
        with closing(chunks):
            yield from chunks
    except miniaudio.DecodeError as error:
        raise StoreError(422, "The WAV could not be decoded.") from error


def write_reference(audio: BinaryIO, path: Path) -> float:
    sample_rate = 24000
    frames = 0
    audible = False
    with wave.open(str(path), "wb") as wav, closing(reference_chunks(audio, sample_rate, 65536)) as chunks:
        wav.setnchannels(1)
        wav.setsampwidth(2)
        wav.setframerate(sample_rate)
        for chunk in chunks:
            frames += len(chunk)
            if frames * 2 + 36 > 0xFFFFFFFF:
                raise StoreError(413, "The converted recording exceeds the WAV format’s 4 GiB limit.")
            audible = audible or any(chunk)
            wav.writeframesraw(chunk)
    if frames < MIN_SECONDS * sample_rate:
        raise StoreError(422, "Choose a WAV at least one second long.")
    if not audible:
        raise StoreError(422, "The sample is silent. Check the recording source and try again.")
    return frames / sample_rate


class WhisperTranscriber:
    def __init__(self) -> None:
        self.model = None

    def transcribe(self, audio: BinaryIO, language: Language) -> dict:
        import numpy as np

        sample_rate = 16000
        detected = LANGUAGE_CODES.get(language)
        parts = []
        with closing(reference_chunks(audio, sample_rate, 120 * sample_rate)) as chunks:
            first = next(chunks, ())
            if len(first) < MIN_SECONDS * sample_rate:
                raise StoreError(422, "Choose a WAV at least one second long.")
            for samples in chain((first,), chunks):
                if not any(samples):
                    continue
                waveform = np.asarray(samples, dtype=np.float32) / 32768.0
                result = self.generate(waveform, detected)
                text = result.text.strip()
                if text:
                    parts.append(text)
                    detected = result.language
        if not parts:
            raise StoreError(422, "Whisper did not detect speech. Try a clearer sample or enter the transcript.")
        language = next((name for name, code in LANGUAGE_CODES.items() if code == detected), "auto")
        return {"text": "\n\n".join(parts), "language": language}

    def generate(self, waveform, language: str | None):
        if self.model is None:
            with MODEL_LOAD_LOCK:
                os.environ["HF_HUB_OFFLINE"] = "1"
                os.environ["HF_HUB_DISABLE_TELEMETRY"] = "1"
                from mlx_audio.stt.utils import load_model

                self.model = load_model(model_path("whisper"))
        return self.model.generate(waveform, language=language, task="transcribe", verbose=None)
