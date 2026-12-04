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
DRAMA_REPOSITORY = "mlx-community/fish-audio-drama-3-4bit"
DRAMA_REVISION = "2b0c8028998533972e77359cce56b8bf1c5d6d4a"
DRAMA_PYTHON = Path(os.environ.get(
    "VOICEGEN_DRAMA3_PYTHON", ROOT / ".runtimes/drama-3/bin/python",
)).expanduser().absolute()
DRAMA_MODEL = Path(os.environ.get(
    "VOICEGEN_DRAMA3_MODEL_DIR", MODEL_DIR / "drama-3-4bit",
)).expanduser().resolve()
DRAMA_FILES = (
    "config.json", "tokenizer.json", "codec.safetensors",
    *(f"model-{index:05d}.safetensors" for index in range(1, 7)),
)
DRAMA_SETUP = "Open Models to download or finish setting up Drama-3 inside VoiceGen."
MODEL_REPOSITORIES = {
    **REPOSITORIES, "suggest": SUGGESTION_REPOSITORY, "whisper": TRANSCRIPTION_REPOSITORY,
    "isolate": ISOLATION_REPOSITORY, "drama": DRAMA_REPOSITORY,
}
MODEL_LOAD_LOCK = Lock()
REQUIRED_FILES = {
    "drama": DRAMA_FILES,
    "isolate": ("config.json", "model.safetensors"),
    "suggest": ("chat_template.jinja", "config.json", "model.safetensors", "tokenizer.json", "tokenizer_config.json"),
    "whisper": ("config.json", "model.safetensors", "tokenizer.json", "tokenizer_config.json"),
    **dict.fromkeys(REPOSITORIES, (
        "config.json", "merges.txt", "model.safetensors", "tokenizer_config.json", "vocab.json",
        "speech_tokenizer/config.json", "speech_tokenizer/model.safetensors",
    )),
}


def drama_installed() -> bool:
    return os.access(DRAMA_PYTHON, os.X_OK) and all((DRAMA_MODEL / name).is_file() for name in DRAMA_FILES)


def model_path(kind: str) -> Path:
    return DRAMA_MODEL if kind == "drama" else MODEL_DIR / MODEL_REPOSITORIES[kind].split("/")[-1]


def model_installed(kind: str) -> bool:
    path = model_path(kind)
    return all((path / name).is_file() for name in REQUIRED_FILES[kind])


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
        # Match the revision used by the Models page for the pinned Drama runtime.
        snapshot_download(repository, local_dir=path, max_workers=3,
                          revision=DRAMA_REVISION if kind == "drama" else None)
        if not model_installed(kind):
            raise RuntimeError(f"Missing model files in {path}")
        print(f"Installed {kind} model.", flush=True)


if __name__ == "__main__":
    main()
