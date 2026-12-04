# VoiceGen

VoiceGen is a local browser app for designing voices and generating new audio from saved voices with Qwen3-TTS or Drama-3. It runs on Apple Silicon through MLX. The browser, API, and inference engines all run on the Mac.

## Run

With the dependencies and models installed, start the server from this directory.

```sh
uv run --no-sync python -m voicegen
```

Open [VoiceGen](http://127.0.0.1:8765). The server binds to loopback. Use `--port 8766` to change the port.

### First-time setup

Install [uv](https://docs.astral.sh/uv/) and use Python 3.12–3.14. The commands below install the locked Python dependencies and download the two 8-bit model packs from Hugging Face, about 6.2 GB combined.

```sh
uv sync --locked --extra mlx
uv run --no-sync python -m voicegen.models
```

Pass `design` or `base` to download or repair just one model. VoiceGen can run offline after setup. The server processes one take at a time and loads each engine on demand. Switching between Qwen and Drama-3 releases the previous engine's models.

### Drama-3 setup

Open **Models** and select **Download** on Drama-3. VoiceGen installs the 4-bit weights in `.models/drama-3-4bit/` and its separate Python environment in `.runtimes/drama-3/`, both inside the VoiceGen folder. No other app or test project is required. VoiceGen launches its own worker. Built with Fish Audio. [Model weights](https://huggingface.co/mlx-community/fish-audio-drama-3-4bit) · [Fish Audio Community License](https://huggingface.co/fishaudio/drama-3/blob/main/LICENSE)

`VOICEGEN_MODEL_DIR` changes the parent folder for all six models, including Drama-3. For an explicit Drama-3 override, set `VOICEGEN_DRAMA3_MODEL_DIR` to its weights folder or `VOICEGEN_DRAMA3_PYTHON` to a separate environment's Python executable with `mlx-audio==0.6.5`. These overrides are optional. Restart VoiceGen after changing them.

### Optional tools

To enable the **Suggest** wands, install the optional Qwen3.5 4B writing model. The 4-bit MLX weights and tokenizer add about 3.1 GB. The model loads on first use, then stays warm.

```sh
uv sync --locked --extra mlx --extra suggestions
uv run --no-sync python -m voicegen.models suggest
```

To enable **Auto-transcribe** in Clone Voice, install the 8-bit Whisper large-v3-turbo model (about 868 MB).

```sh
uv run --no-sync python -m voicegen.models whisper
```

To enable **Isolate voice**, install the MossFormer2 SE 48 kHz speech enhancement model (about 221 MB).

```sh
uv run --no-sync python -m voicegen.models isolate
```

## Use the app

Open **Models** at the bottom of the voice library to manage all six model packs. Each card shows its purpose, size, and readiness; the page also shows free disk space. **Download** starts a background transfer with byte progress and speed. **Cancel** retains partial files, **Resume** continues them, and **Retry** continues after a failure. You can leave the page or reload the browser while downloading. After restarting VoiceGen, select **Resume** on an interrupted download.

Downloads use public Hugging Face repositories and require no account. Existing Hugging Face credentials, if configured, are honored automatically. Downloads are pinned to one revision so resumed files match. VoiceGen checks remaining disk space and verifies downloaded weight checksums. Missing Python runtimes are installed with `uv`; Drama-3 retains its separate environment and pinned `mlx-audio==0.6.5`. Model files already present are reused. Only one model downloads at a time.

Transfer state and logs live in `.data/model-downloads/<model>/`; resumable partial files stay beside the model in `.voicegen-downloads/<revision>/`. Cancel does not remove these files.

1. In **Create Voice**, write a voice description and generate one or more takes from the audition script. Play them and save your favorite as a named voice.
2. In **Generate Audio**, choose a saved voice and enter new text. Each completed take has playback, waveform seeking, WAV download, and discard controls.
3. **Discard** removes the take and its WAV. A saved voice owns a separate copy of the audition, so you can discard the audition and still use the template. Deleting a saved voice leaves previously generated speech available.

The small **X** on a queued or generating take removes it and stops its generation. Cancelling a running take releases that engine's worker. Its next take reloads the model.

The **Model** selector in Create Voice and Generate Audio defaults to Qwen3-TTS. Each take shows the model that generated it. Both models use the same voice library. Drama-3 auditions use experimental casting from a text description. Review the transcript when saving one as a voice.

In **Generate Audio**, Drama-3 follows the script's language and accepts delivery cues such as `[whispers]` and `[laughs]`. To make a dialogue, select a second saved voice and prefix the lines with `<|speaker:0|>` or `<|speaker:1|>`.

The **Suggest** wand on either Create Voice field drafts from the other field and the selected language. Voice direction is written in English. Audition scripts use the selected speech language, with Auto inferring it from the source. Drafts are editable, and **Undo** restores the previous field value.

In **Generate Audio**, **Suggest** drafts a short script using the selected voice. **Auto** follows the saved voice's language or infers it from the reference transcript.

**Voice gender** guides the description wand. For an audition, VoiceGen applies the selection when the description omits gender. An explicit gender cue in the description takes precedence. **Neutral** requests a gender-neutral voice.

### Clone Voice

1. Upload a WAV or choose **Record**, then select **Microphone** or **System audio**. Use a clear sample with one speaker. Uploaded references must be at least one second long. Recording inside VoiceGen and voice isolation support clips of about one minute.
2. **System audio** records the sound currently playing on the Mac. On first use, grant **VoiceGen Audio Recorder** permission to record system audio in macOS. **Microphone** uses your browser’s microphone permission.
3. If the sample has music or other background sound, select **Isolate voice** and compare the two players. **Use isolated audio** switches the reference used for transcription and saving. **Discard preview** keeps the current reference. Any transcript you’ve entered stays editable.
4. Select **Auto-transcribe** or type the transcript. Review it against the active reference, then select **Save cloned voice**. The voice appears in the shared library for **Generate Audio**.

VoiceGen stores the full uploaded reference. The generation engines have their own memory and context requirements, which increase with reference length. A recording can be saved even when an engine cannot use its full length.

On a fresh checkout, build the system audio recorder once using the macOS Swift toolchain. System audio requires macOS 14.2 or newer.

```sh
uv run --no-sync python -m voicegen.system_audio --build
```

Local data lives in `.data/`, including the SQLite database and both audio libraries. All models live in `.models/`. Qwen, the writing model, Whisper, and MossFormer2 use VoiceGen's main `.venv/`; Drama-3 uses `.runtimes/drama-3/` because it requires a different MLX Audio version. These folders are excluded from Git. Set `VOICEGEN_DATA_DIR` or `VOICEGEN_MODEL_DIR` to use a different data or model directory. Each data directory is served by one VoiceGen process.

## API

The browser uses the same API as scripts and potential MCP clients. All routes below are relative to `http://127.0.0.1:8765/api/v1`. The full contract is available as [OpenAPI JSON](http://127.0.0.1:8765/api/v1/openapi.json).

| Method and path | Function |
| --- | --- |
| `GET /status` | TTS, writing, transcription, and isolation model installation plus audio queue status |
| `GET /models` | All model packs, readiness, free disk space, transfer state, byte counts, speed, and errors |
| `POST /models/{kind}/download` | Start, resume, or retry a model download; returns HTTP 202. `kind`: `design`, `base`, `drama`, `suggest`, `whisper`, or `isolate` |
| `DELETE /models/{kind}/download` | Cancel a transfer and keep partial files for resuming |
| `POST /isolations` | Reduce background noise in the multipart `audio` WAV using MossFormer2 SE. Returns an `audio/wav` preview without saving to the library |
| `POST /transcriptions` | Transcribe a WAV locally with Whisper. Multipart fields are `audio` and optional `language`. Returns text for review |
| `POST /system-recordings` | Start macOS system audio capture |
| `GET /system-recordings/{id}` | Check capture status and get the WAV URL when ready |
| `POST /system-recordings/{id}/stop` | Finish the capture and prepare the WAV |
| `DELETE /system-recordings/{id}` | Cancel or discard the temporary recording |
| `POST /suggestions` | Draft text locally from `target` (`description` or `script`), `source`, and optional `language`. Descriptions accept optional `gender`. Scripts accept optional `reference_text` for voice and language context. Returns `text` and `model` |
| `POST /designs` | Queue an audition with `prompt`, `text`, and optional `language`, `gender`, and `model` |
| `POST /generations` | Queue speech with `voice_id`, `text`, and optional `language` and `model`. Drama-3 also accepts `second_voice_id` for dialogue |
| `GET /takes` | List takes, optionally filtered by `?mode=design` or `?mode=speech` |
| `GET /takes/{id}` | Read a take’s status and its audio URL once ready |
| `GET /takes/{id}/audio` | Play or retrieve its WAV. Add `?download=true` for an attachment |
| `DELETE /takes/{id}` | Cancel a queued or running take, or discard a finished take, and remove its file |
| `POST /voices` | Save an audition as a voice with `take_id`, `name`, and optional reviewed `transcript` |
| `POST /voices/clone` | Save a clone from multipart fields `audio` (WAV), `name`, reviewed `transcript`, and optional `language` |
| `GET /voices` | List saved voices |
| `GET /voices/{id}` | Read a saved voice and its reference audio URL |
| `GET /voices/{id}/audio` | Retrieve the reference WAV |
| `DELETE /voices/{id}` | Delete a voice and its reference WAV |

For example, queue an audition with:

```sh
curl -i http://127.0.0.1:8765/api/v1/designs \
  -H 'Content-Type: application/json' \
  -d '{"prompt":"Warm, low voice with a light London accent and a steady conversational pace.","text":"The city was quiet when we set out. By the time we reached the river, the whole sky had changed.","language":"english"}'
```

Generation returns HTTP `202` with a take ID and a `Location` header. Poll that URL until `status` is `ready` or `failed`. A ready take includes an `audio_url`, sample duration, generation time, waveform peaks, and the model used. Pass `model: "drama-3"` to select Drama-3. The default is `"qwen3-tts"`, including takes created before model selection was added. Language defaults to `auto`. Explicit names are lowercase, such as `english` or `german`.
API callers can pass `gender` as `male`, `female`, or `neutral`. Omit it to generate without a selector hint.

VoiceGen uses [Qwen3-TTS](https://github.com/QwenLM/Qwen3-TTS), [MLX Audio](https://github.com/Neywa-Labs/mlx-audio), and the locally bundled [Instrument Sans font](voicegen/web/fonts/instrument-sans-OFL.txt).
