import json
import logging
import os
import platform
import re
import subprocess
import sys
import wave
from pathlib import Path
from threading import RLock

from .models import DRAMA_MODEL, DRAMA_PYTHON, DRAMA_SETUP, MODEL_LOAD_LOCK, ROOT, drama_installed, model_installed, model_path

log = logging.getLogger(__name__)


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


def check_reference_memory(model: str, duration_seconds: float) -> None:
    # The installed codecs materialize a dense attention mask before downsampling.
    # These frame rates follow the encoder strides. Two bytes per entry is a lower bound.
    frame_rate = 44100 / 512 if model == "drama-3" else 24000 / (8 * 6 * 5 * 4)
    frames = int(duration_seconds * frame_rate)
    memory = os.sysconf("SC_PHYS_PAGES") * os.sysconf("SC_PAGE_SIZE")
    if frames * frames * 2 > memory:
        name = "Drama-3" if model == "drama-3" else "Qwen3-TTS"
        raise EngineError(
            f"{name} cannot process this full reference on this Mac. "
            "Its audio encoder alone needs more memory than is installed. Try a shorter reference."
        )


def waveform_peaks(audio) -> list[float]:
    import numpy as np

    peaks = np.array([np.max(np.abs(chunk)) for chunk in np.array_split(audio, min(72, audio.size))])
    return np.round(peaks / peaks.max(), 3).tolist()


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

    def unload(self) -> None:
        if self.loaded:
            import mlx.core as mx

            self.loaded.clear()
            mx.clear_cache()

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
        return audio.size / sample_rate, waveform_peaks(audio)


class WorkerEngine:
    def __init__(self, model: str = "qwen3-tts") -> None:
        self.model = model
        self.process = None
        self.lock = RLock()
        self.active_cancel = None

    def start(self) -> subprocess.Popen:
        if self.process is not None and self.process.poll() is None:
            return self.process
        self.close()
        if self.model == "drama-3":
            if not drama_installed():
                raise EngineError(DRAMA_SETUP)
            command = [
                str(DRAMA_PYTHON.absolute()), "-I", "-u",
                str(Path(__file__).with_name("drama_worker.py")), str(DRAMA_MODEL.absolute()),
            ]
        else:
            command = [sys.executable, "-u", "-m", "voicegen.qwen_worker"]
        env = {**os.environ, "HF_HUB_OFFLINE": "1", "HF_HUB_DISABLE_TELEMETRY": "1"}
        try:
            self.process = subprocess.Popen(
                command, cwd=ROOT, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                text=True, encoding="utf-8", env=env,
            )
        except OSError as error:
            log.exception("Could not start the %s worker", self.model)
            raise EngineError(f"Could not start {self.model}. Check the VoiceGen server log.") from error
        return self.process

    def close(self) -> None:
        process, self.process = self.process, None
        if process is None:
            return
        try:
            process.stdin.close()
        except BrokenPipeError:
            pass
        process.stdout.close()
        try:
            process.wait(timeout=4)
        except subprocess.TimeoutExpired:
            process.terminate()
            try:
                process.wait(timeout=2)
            except subprocess.TimeoutExpired:
                process.kill()
                process.wait()

    def unload(self) -> None:
        self.close()

    def cancel(self, cancelled) -> None:
        with self.lock:
            process = self.process
            if self.active_cancel is cancelled and process is not None and process.poll() is None:
                try:
                    process.kill()
                except ProcessLookupError:
                    pass

    def synthesize(self, take: dict, reference, output: Path, cancelled=None) -> tuple[float, list[float]]:
        import numpy as np

        references = reference if self.model == "drama-3" else ([reference] if reference else [])
        with self.lock:
            if cancelled is not None and cancelled.is_set():
                raise EngineError("Generation cancelled.")
            process = self.start()
            self.active_cancel = cancelled
        request = {
            "take": take,
            "references": [(str(audio), transcript) for audio, transcript in references],
            "output": str(output),
        }
        try:
            process.stdin.write(json.dumps(request) + "\n")
            process.stdin.flush()
            result = json.loads(process.stdout.readline())
        except (OSError, ValueError) as error:
            self.close()
            raise EngineError(f"The {self.model} worker stopped. Check the VoiceGen server log and retry.") from error
        finally:
            with self.lock:
                self.active_cancel = None
        if result.get("error"):
            raise EngineError(result["error"])

        with wave.open(str(output), "rb") as wav:
            sample_rate = wav.getframerate()
            audio = np.frombuffer(wav.readframes(wav.getnframes()), dtype="<i2").astype(np.float32)
        return audio.size / sample_rate, waveform_peaks(audio)


class DramaEngine(WorkerEngine):
    def __init__(self) -> None:
        super().__init__("drama-3")
