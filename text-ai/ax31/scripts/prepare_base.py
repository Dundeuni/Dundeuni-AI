"""Explicitly download only the pinned public base files, then verify their hashes."""
import argparse
import json
import os
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from ax_text.artifacts import verify_file  # noqa: E402


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--target", type=Path, default=ROOT / "runtime/ax-base")
    args = parser.parse_args()
    target = args.target.resolve()
    target.mkdir(parents=True, exist_ok=True)
    manifest = json.loads((ROOT / "assets/MODEL_MANIFEST.json").read_text(encoding="utf-8"))
    from huggingface_hub import hf_hub_download
    for name, record in manifest["base_files"].items():
        if Path(name).name != name:
            raise ValueError("Invalid base filename")
        path = target / name
        if not path.is_file():
            hf_hub_download(repo_id=manifest["base_model"], filename=name,
                            revision=manifest["base_revision"], local_dir=str(target),
                            token=os.environ.get("HF_TOKEN") or False)
        verify_file(path, record["sha256"])
        print(f"verified {name}", flush=True)


if __name__ == "__main__":
    main()
