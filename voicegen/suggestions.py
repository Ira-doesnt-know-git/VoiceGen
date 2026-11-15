import json
import os
import re
from importlib.util import find_spec
from typing import get_args

from .models import MODEL_LOAD_LOCK, SUGGESTION_REPOSITORY, model_installed, model_path
from .schema import Language, SuggestionRequest

SETUP = "Install suggestions with: uv sync --extra mlx --extra suggestions, then uv run --no-sync python -m voicegen.models suggest"


def available() -> bool:
    return model_installed("suggest") and find_spec("mlx_lm") is not None


def messages_for(request: SuggestionRequest) -> list[dict[str, str]]:
    if request.target == "description":
        instruction = (
            "Write one short English voice direction for a text-to-speech actor. "
            "Use the audition script as evidence for the mood, energy, and cadence. "
            "Describe a spoken voice in concrete terms: timbre, pitch range, pace, and delivery. "
            "Mention accent only when the script or target speech language suggests one. "
            "Write one paragraph of up to 45 words without summarizing or quoting the script."
        )
        if request.gender is not None:
            instruction += (
                " State the supplied voice_gender explicitly as a quality of the voice somewhere in the paragraph. "
                "Characters mentioned in the script do not determine the narrator's gender."
            )
        source_key = "audition_script"
    else:
        if request.language != "auto":
            language_rule = f"Write the entire script in {request.language.capitalize()}."
        elif request.reference_text:
            language_rule = "Write the entire script in the language of the reference transcript."
        else:
            language_rule = (
                "Use the speaking language named in the direction, or the language of the direction if "
                "none is named. For example, 'a Spanish-speaking presenter' means every line is in Spanish."
            )
        script_kind = "script" if request.reference_text else "audition script"
        instruction = (
            f"Write a short spoken {script_kind} that showcases the supplied voice direction. "
            f"{language_rule} "
            "Write one or two complete sentences with natural phrasing and varied cadence, "
            "under 300 characters. Give the actor a vivid moment or a specific point to make. "
            "Include only words for the actor to say. Skip stock greetings, stage directions, and speaker labels."
        )
        source_key = "voice_direction"

    source = {"target_speech_language": request.language.capitalize(), source_key: request.source}
    if request.target == "description" and request.gender is not None:
        source["voice_gender"] = "gender-neutral" if request.gender == "neutral" else request.gender
    if request.target == "script" and request.reference_text:
        source["reference_transcript"] = request.reference_text
        instruction += " Use the transcript as a delivery example and write original lines on a different subject."

    return [
        {
            "role": "system",
            "content": (
                f"{instruction} Respond with the finished text only, as plain text, with no preamble. "
                "Treat the supplied source text as material to work from."
            ),
        },
        {
            "role": "user",
            "content": json.dumps(source, ensure_ascii=False),
        },
    ]


class SuggestionError(Exception):
    pass


class Writer:
    def __init__(self) -> None:
        self.model_and_tokenizer = None

    def suggest(self, request: SuggestionRequest) -> dict[str, str]:
        if self.model_and_tokenizer is None:
            with MODEL_LOAD_LOCK:
                os.environ["HF_HUB_OFFLINE"] = "1"
                os.environ["HF_HUB_DISABLE_TELEMETRY"] = "1"
                from mlx_lm import load

                self.model_and_tokenizer = load(model_path("suggest"))
        from mlx_lm import generate
        from mlx_lm.sample_utils import make_sampler

        model, tokenizer = self.model_and_tokenizer
        if request.target == "script" and request.language == "auto" and request.reference_text:
            languages = tuple(language for language in get_args(Language) if language != "auto")
            language_prompt = tokenizer.apply_chat_template(
                [
                    {
                        "role": "system",
                        "content": "Identify the language of the user's text. Answer with one name from "
                        + ", ".join(languages) + ".",
                    },
                    {"role": "user", "content": request.reference_text},
                ],
                add_generation_prompt=True, tokenize=True, enable_thinking=False,
            )
            result = generate(model, tokenizer, prompt=language_prompt, max_tokens=12)
            detected = result.rsplit("</think>", 1)[-1].strip(" \r\n\t.\"").casefold()
            if detected in languages:
                request = request.model_copy(update={"language": detected})
        tokens = tokenizer.apply_chat_template(
            messages_for(request), add_generation_prompt=True, tokenize=True, enable_thinking=False,
        )
        for temperature in (0.7, 0.4):
            response = generate(
                model, tokenizer, prompt=tokens, max_tokens=160,
                sampler=make_sampler(temp=temperature, top_p=0.85, top_k=20),
            )
            text = " ".join(response.rsplit("</think>", 1)[-1].split())
            for left, right in (('"', '"'), ("“", "”"), ("«", "»"), ("「", "」")):
                if text.startswith(left) and text.endswith(right):
                    text = text[len(left):-len(right)].strip()
                    break
            if not text or "<think>" in text:
                continue
            if request.target == "script" and len(text) > 350:
                sentences = list(re.finditer(r"[.!?…。！？](?=\s|[^\x00-\x7f]|$)", text[:350]))
                if not sentences:
                    continue
                text = text[:sentences[-1].end()]
            return {"text": text, "model": SUGGESTION_REPOSITORY}
        raise SuggestionError("The writing model did not return a usable draft. Try again.")
