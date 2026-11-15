import os
import platform
import re
import wave
from pathlib import Path

from .models import MODEL_LOAD_LOCK, model_installed, model_path


def speech_sections(text: str):
    # Bound the amount the model speaks in one pass while keeping sentence breaks.
    limit = 800
    while len(text) > limit:
        stops = list(re.finditer(r"[.!?…。！？](?:\s+|(?=[^\x00-\x7f]))|\n+", text[:limit]))
        cut = stops[-1].end() if stops and stops[-1].end() > limit // 3 else text.rfind(" ", 0, limit)
        if cut < limit // 3:
            cut = limit
        yield text[:cut].strip()
        text = text[cut:].strip()
    if text:
        yield text


class EngineError(Exception):
    pass


class QwenEngine:
    def __init__(self) -> None:
        self.loaded = {}

    def get_model(self, kind: str):
        if kind not in self.loaded:
            if platform.system() != "Darwin" or platform.machine() != "arm64":
                raise EngineError("Qwen3-TTS requires an Apple Silicon Mac for this app.")
            if not model_installed(kind):
                raise EngineError(f"Install the {kind} model with: uv run --extra mlx python -m voicegen.models {kind}")
            with MODEL_LOAD_LOCK:
                os.environ["HF_HUB_OFFLINE"] = "1"
                os.environ["HF_HUB_DISABLE_TELEMETRY"] = "1"
                try:
                    from mlx_audio.tts.utils import load_model
                except ImportError as error:
                    raise EngineError("Install MLX Audio with: uv sync --extra mlx") from error
                self.loaded[kind] = load_model(model_path(kind))
        return self.loaded[kind]

    def synthesize(self, take: dict, reference: tuple[Path, str] | None, output: Path) -> tuple[float, list[float]]:
        is_design = take["mode"] == "design"
        model = self.get_model("design" if is_design else "base")
        import numpy as np

        options = {"lang_code": take["language"]}
        if is_design:
            options["instruct"] = take["prompt"]
            sections = (take["text"],)
        else:
            reference_path, reference_text = reference
            options.update(ref_audio=str(reference_path), ref_text=reference_text)
            sections = speech_sections(take["text"])

        pieces = []
        sample_rate = model.sample_rate
        for index, text in enumerate(sections):
            section_audio = []
            for result in model.generate(text, **options):
                if result.sample_rate != sample_rate:
                    raise EngineError("Qwen returned an unexpected audio sample rate.")
                samples = np.asarray(result.audio, dtype=np.float32).reshape(-1)
                if samples.size:
                    section_audio.append(samples)
            if not section_audio:
                raise EngineError("Qwen returned an empty clip. Try again with a complete sentence.")
            if index:
                pieces.append(np.zeros(round(sample_rate * 0.16), dtype=np.float32))
            pieces.extend(section_audio)

        audio = np.concatenate(pieces)
        if not np.isfinite(audio).all() or np.max(np.abs(audio)) < 0.0001:
            raise EngineError("Qwen returned unusable audio. Try another take.")
        pcm = (np.clip(audio, -1, 1) * 32767).astype("<i2")
        with wave.open(str(output), "wb") as wav:
            wav.setnchannels(1)
            wav.setsampwidth(2)
            wav.setframerate(sample_rate)
            wav.writeframes(pcm.tobytes())
        peaks = np.array([np.max(np.abs(chunk)) for chunk in np.array_split(audio, min(72, audio.size))])
        peaks = np.round(peaks / peaks.max(), 3).tolist()
        return audio.size / sample_rate, peaks
