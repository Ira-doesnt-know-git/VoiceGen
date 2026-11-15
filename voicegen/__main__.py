import argparse

import uvicorn


def main() -> None:
    parser = argparse.ArgumentParser(description="Run the VoiceGen local web app.")
    parser.add_argument("--port", type=int, default=8765)
    args = parser.parse_args()
    uvicorn.run("voicegen.app:app", host="127.0.0.1", port=args.port, log_level="info", access_log=False)


if __name__ == "__main__":
    main()
