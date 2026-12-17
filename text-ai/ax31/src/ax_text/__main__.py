"""Run exactly one model worker; CPU/CUDA choice is controlled by the environment."""
import argparse
import os

import uvicorn


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--host", default=os.environ.get("AI_TEXT_HOST", "127.0.0.1"))
    parser.add_argument("--port", type=int, default=int(os.environ.get("AI_TEXT_PORT", "8770")))
    args = parser.parse_args()
    if not 1 <= args.port <= 65535:
        parser.error("Port must be between 1 and 65535")
    uvicorn.run("ax_text.api:app", host=args.host, port=args.port, workers=1, access_log=False,
                timeout_keep_alive=5, limit_concurrency=8)


if __name__ == "__main__":
    main()
