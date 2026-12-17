"""Verify exact model assets before loading any weights."""
import hashlib
import json
import os
from pathlib import Path


def sha256(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def verify_file(path, expected):
    path = Path(path)
    if not path.is_file() or sha256(path) != expected:
        raise ValueError(f"Model asset missing or SHA-256 mismatch: {path.name}")


def verify_assets(settings):
    manifest = json.loads((settings.root / "assets/MODEL_MANIFEST.json").read_text(encoding="utf-8"))
    if manifest["base_revision"] != settings.policy["base_revision"]:
        raise ValueError("Base revision does not match the serving policy")
    if manifest["adapter"]["sha256"] != settings.policy["adapter_sha256"]:
        raise ValueError("Adapter and policy do not match")
    for name, record in manifest["base_files"].items():
        if Path(name).name != name:
            raise ValueError("Invalid base artifact name")
        verify_file(settings.base_dir / name, record["sha256"])
    adapter = Path(os.environ.get("AI_TEXT_ADAPTER_PATH",
                                  settings.root / "assets/epoch-31.safetensors"))
    verify_file(adapter, manifest["adapter"]["sha256"])
    return adapter
