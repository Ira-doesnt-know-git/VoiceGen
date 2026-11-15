import argparse
import os
from pathlib import Path
from threading import Lock

ROOT = Path(__file__).resolve().parent.parent
MODEL_DIR = Path(os.environ.get("VOICEGEN_MODEL_DIR", ROOT / ".models")).expanduser().resolve()
REPOSITORIES = {
    "design": "mlx-community/Qwen3-TTS-12Hz-1.7B-VoiceDesign-8bit",
    "base": "mlx-community/Qwen3-TTS-12Hz-1.7B-Base-8bit",
}
SUGGESTION_REPOSITORY = "mlx-community/Qwen3.5-4B-4bit"
TRANSCRIPTION_REPOSITORY = "mlx-community/whisper-large-v3-turbo-asr-8bit"
ISOLATION_REPOSITORY = "starkdmi/MossFormer2-SE"
MODEL_REPOSITORIES = {
    **REPOSITORIES, "suggest": SUGGESTION_REPOSITORY, "whisper": TRANSCRIPTION_REPOSITORY,
    "isolate": ISOLATION_REPOSITORY,
}
MODEL_LOAD_LOCK = Lock()


def model_path(kind: str) -> Path:
    return MODEL_DIR / MODEL_REPOSITORIES[kind].split("/")[-1]


def model_installed(kind: str) -> bool:
    path = model_path(kind)
    if kind == "isolate":
        return all((path / name).is_file() for name in ("config.json", "model.safetensors"))
    if kind == "suggest":
        return all((path / name).is_file() for name in (
            "chat_template.jinja", "config.json", "model.safetensors", "tokenizer.json", "tokenizer_config.json",
        ))
    if kind == "whisper":
        return all((path / name).is_file() for name in (
            "config.json", "model.safetensors", "tokenizer.json", "tokenizer_config.json",
        ))
    return all((path / name).is_file() for name in (
        "config.json",
        "merges.txt",
        "model.safetensors",
        "tokenizer_config.json",
        "vocab.json",
        "speech_tokenizer/config.json",
        "speech_tokenizer/model.safetensors",
    ))


def main() -> None:
    parser = argparse.ArgumentParser(description="Download local VoiceGen models. The default installs both TTS models.")
    parser.add_argument("model", nargs="?", default="all", choices=("all", *MODEL_REPOSITORIES))
    args = parser.parse_args()
    from huggingface_hub import snapshot_download

    kinds = REPOSITORIES if args.model == "all" else (args.model,)
    for kind in kinds:
        path = model_path(kind)
        repository = MODEL_REPOSITORIES[kind]
        print(f"Downloading {repository} to {path}", flush=True)
        snapshot_download(repository, local_dir=path, max_workers=3)
        if not model_installed(kind):
            raise RuntimeError(f"Missing model files in {path}")
        print(f"Installed {kind} model.", flush=True)


if __name__ == "__main__":
    main()
