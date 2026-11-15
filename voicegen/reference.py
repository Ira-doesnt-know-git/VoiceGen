import io
import os
import wave
from typing import BinaryIO

import miniaudio

from .models import MODEL_LOAD_LOCK, model_path
from .schema import Language
from .storage import StoreError

MAX_BYTES = 48 * 1024 * 1024
MIN_SECONDS = 1
MAX_SECONDS = 60
LANGUAGE_CODES = {
    "chinese": "zh", "english": "en", "french": "fr", "german": "de", "italian": "it",
    "japanese": "ja", "korean": "ko", "portuguese": "pt", "russian": "ru", "spanish": "es",
}


def read_reference(audio: BinaryIO) -> bytes:
    data = audio.read(MAX_BYTES + 1)
    if len(data) > MAX_BYTES:
        raise StoreError(413, "The WAV is larger than 48 MiB.")
    try:
        info = miniaudio.wav_get_info(data)
    except miniaudio.DecodeError as error:
        raise StoreError(422, "Choose a readable WAV file or record a new sample.") from error
    if not MIN_SECONDS <= info.duration <= MAX_SECONDS:
        raise StoreError(422, "Choose a WAV between 1 and 60 seconds long.")
    return data


def decode_reference(data: bytes, sample_rate: int) -> miniaudio.DecodedSoundFile:
    try:
        sound = miniaudio.decode(data, nchannels=1, sample_rate=sample_rate)
    except miniaudio.DecodeError as error:
        raise StoreError(422, "The WAV could not be decoded.") from error
    if not MIN_SECONDS * sample_rate <= sound.num_frames <= MAX_SECONDS * sample_rate:
        raise StoreError(422, "Choose a WAV between 1 and 60 seconds long.")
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


def reference_wav(data: bytes) -> tuple[bytes, float]:
    audio = decode_reference(data, sample_rate=24000)
    return pcm_wav(audio.samples.tobytes(), audio.sample_rate), audio.num_frames / audio.sample_rate


class WhisperTranscriber:
    def __init__(self) -> None:
        self.model = None

    def transcribe(self, data: bytes, language: Language) -> dict:
        import numpy as np

        sound = decode_reference(data, sample_rate=16000)
        if self.model is None:
            with MODEL_LOAD_LOCK:
                os.environ["HF_HUB_OFFLINE"] = "1"
                os.environ["HF_HUB_DISABLE_TELEMETRY"] = "1"
                from mlx_audio.stt.utils import load_model

                self.model = load_model(model_path("whisper"))
        waveform = np.asarray(sound.samples, dtype=np.float32) / 32768.0
        result = self.model.generate(
            waveform, language=LANGUAGE_CODES.get(language), task="transcribe", verbose=None,
        )
        text = result.text.strip()
        if not text:
            raise StoreError(422, "Whisper did not detect speech. Try a clearer sample or enter the transcript.")
        detected = next((name for name, code in LANGUAGE_CODES.items() if code == result.language), "auto")
        return {"text": text, "language": detected}
