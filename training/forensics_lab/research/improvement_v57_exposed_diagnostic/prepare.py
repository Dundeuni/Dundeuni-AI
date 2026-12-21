"""Use the same manifest for FUSED and MaskCLIP on the adaptation split."""

import hashlib
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent


def main():
    raw = (HERE.parent / "fresh_partial/manifest.json").read_bytes()
    digest = hashlib.sha256(raw).hexdigest()
    lock = json.loads((HERE / "split_lock.json").read_bytes())
    if lock["source_sha256"] != digest:
        raise ValueError("Manifest differs from the locked split")
    protocol = {
        "manifest_sha256": digest,
        "training_conditions": ["original", "jpeg90", "jpeg85"],
    }
    for name, data in [
        ("manifest.json", raw),
        ("protocol.json", json.dumps(protocol, indent=2).encode()),
    ]:
        path = HERE / name
        if path.exists():
            if json.loads(path.read_bytes()) != json.loads(data):
                raise ValueError(f"Conflicting input: {name}")
        else:
            with path.open("xb") as fh:
                fh.write(data)


if __name__ == "__main__":
    main()
