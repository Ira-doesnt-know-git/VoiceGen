"""Run with the separate Drama-3 Python environment."""

import json
import sys
import traceback
import wave
from contextlib import redirect_stdout
from pathlib import Path
from time import perf_counter


def audition(model, description, text):
    import mlx.core as mx
    import numpy as np
    from mlx_audio.tts.models.fish_drama3.drama3 import (
        DEFAULT_TEMPERATURE, DEFAULT_TOP_K, DEFAULT_TOP_P, _Voice,
    )

    # Fish Audio's scene casting format assigns the audition line to one described character.
    direction = " ".join(description.split())
    line = " ".join(text.split())
    system = (
        "<|im_start|>system\nScene: a voice audition.\nCharacters:\n"
        f"- Alex: {direction}\nVoice every line of the script in order, "
        "with <|audio_separator|> between consecutive lines.<|im_end|>\n"
    )
    user = f"<|im_start|>user\nAlex: {line}<|im_end|>\n<|im_start|>assistant\n<|voice|>"
    system_ids = model.tokenizer.encode(system).ids
    ids = system_ids + model.tokenizer.encode(user).ids
    rows = np.zeros((len(ids), 1 + model.num_codebooks), dtype=np.int32)
    rows[:, 0] = ids
    started = perf_counter()
    model.codec.reset_streaming_state()
    try:
        codes = list(model._frames(
            mx.array(rows), len(system_ids), _Voice([]), 600,
            DEFAULT_TEMPERATURE, DEFAULT_TOP_K, DEFAULT_TOP_P,
        ))
        if len(codes) >= 600:
            raise ValueError("The audition reached its duration limit. Try a shorter line or generate another take.")
        return np.asarray(model._result(codes, 0, started, False, True).audio, dtype=np.float32)
    finally:
        mx.clear_cache()


def generate(model, text, voices, description, output):
    import numpy as np

    if description:
        parts = [audition(model, description, text)]
    else:
        clips = [audio for audio, _ in voices]
        transcripts = [transcript for _, transcript in voices]
        if len(voices) == 2:
            transcripts = [f"<|speaker:{index}|> {value}" for index, value in enumerate(transcripts)]
        parts = [
            np.asarray(result.audio, dtype=np.float32).reshape(-1)
            for result in model.generate(text=text, ref_audio=clips, ref_text=transcripts)
        ]

    if not parts or not any(part.size for part in parts):
        raise ValueError("Drama-3 returned an empty take. Try generating another.")
    audio = np.concatenate(parts)
    if not np.isfinite(audio).all() or np.max(np.abs(audio)) < 0.0001:
        raise ValueError("Drama-3 returned a silent or invalid take. Try generating another.")
    samples = (np.clip(audio, -1, 1) * 32767).astype("<i2")
    with wave.open(output, "wb") as wav:
        wav.setparams((1, 2, model.sample_rate, 0, "NONE", "not compressed"))
        wav.writeframes(samples.tobytes())


def main():
    model_path = Path(sys.argv[1])
    model = None
    protocol = sys.stdout
    with redirect_stdout(sys.stderr):
        import mlx.core as mx
        from mlx_audio.tts.utils import load_model

        mx.set_cache_limit(512 * 1024**2)
        for line in sys.stdin:
            try:
                if model is None:
                    model = load_model(model_path)
                request = json.loads(line)
                take = request["take"]
                generate(model, take["text"], request["references"], take["prompt"], request["output"])
                result = {}
            except ValueError as error:
                result = {"error": str(error)}
            except Exception:
                traceback.print_exc()
                result = {"error": "Drama-3 generation failed. Check the VoiceGen server log."}
            print(json.dumps(result), file=protocol, flush=True)


if __name__ == "__main__":
    main()
