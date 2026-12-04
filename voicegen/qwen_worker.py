"""Keep Qwen inference in a process that can be stopped between takes."""

import json
import sys
import traceback
from contextlib import redirect_stdout
from pathlib import Path

from .engine import EngineError, QwenEngine


def main() -> None:
    engine = QwenEngine()
    protocol = sys.stdout
    with redirect_stdout(sys.stderr):
        for line in sys.stdin:
            try:
                request = json.loads(line)
                references = request["references"]
                reference = (Path(references[0][0]), references[0][1]) if references else None
                engine.synthesize(request["take"], reference, Path(request["output"]))
                result = {}
            except (EngineError, ValueError) as error:
                result = {"error": str(error)}
            except Exception:
                traceback.print_exc()
                result = {"error": "Qwen3-TTS generation failed. Check the VoiceGen server log."}
            print(json.dumps(result), file=protocol, flush=True)


if __name__ == "__main__":
    main()
