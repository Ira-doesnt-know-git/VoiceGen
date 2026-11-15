import os

from .models import MODEL_LOAD_LOCK, model_path
from .reference import decode_reference, pcm_wav
from .storage import StoreError

SAMPLE_RATE = 48000


class DialogueIsolator:
    def __init__(self) -> None:
        self.model = None

    def load(self):
        with MODEL_LOAD_LOCK:
            os.environ["HF_HUB_OFFLINE"] = "1"
            os.environ["HF_HUB_DISABLE_TELEMETRY"] = "1"
            import mlx.core as mx
            from mlx_audio.sts import MossFormer2SEModel

            class LocalMossFormer2(MossFormer2SEModel):
                @staticmethod
                def _enable_fast_layer_norm() -> None:
                    # MLX already uses fast LayerNorm. Keep the shared class intact for the other models.
                    pass

            model = LocalMossFormer2.from_pretrained(str(model_path("isolate")))
            if model.config.sample_rate != SAMPLE_RATE:
                raise RuntimeError("Unexpected MossFormer2 sample rate.")
            model.eval()
            mx.eval(model.parameters())
        return model

    def isolate(self, data: bytes) -> bytes:
        import numpy as np

        sound = decode_reference(data, sample_rate=SAMPLE_RATE)
        if self.model is None:
            self.model = self.load()
        waveform = np.asarray(sound.samples, dtype=np.float32) / 32768.0
        config = self.model.config
        hop = config.win_inc
        # Align the final analysis frame so the reconstructed audio covers the full clip.
        padded = np.pad(waveform, (0, (-waveform.size) % hop))
        enhanced = self.model.enhance(
            padded, chunked=padded.size > config.one_time_decode_length * SAMPLE_RATE,
        )
        dialogue = np.asarray(enhanced, dtype=np.float32).reshape(-1)[:waveform.size]
        if dialogue.size != waveform.size or not np.isfinite(dialogue).all():
            raise RuntimeError("MossFormer2 returned an invalid clip.")
        if np.max(np.abs(dialogue)) < 0.0001:
            raise StoreError(422, "MossFormer2 did not produce audible output. Try another sample.")
        pcm = (np.clip(dialogue, -1, 1) * 32767).astype("<i2")
        return pcm_wav(pcm.tobytes(), SAMPLE_RATE)
