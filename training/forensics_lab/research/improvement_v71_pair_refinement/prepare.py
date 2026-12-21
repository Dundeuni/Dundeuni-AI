"""Bind the supplied training script to the base head and feature protocol."""

import hashlib
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
RESEARCH = HERE.parent


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    script = HERE / "train.py"
    protocol = {
        "training_script_sha256": sha(script),
        "base_head_sha256": sha(
            RESEARCH / "improvement_v61_residual_adapter/frozen.json"
        ),
        "embedding_protocol_sha256": sha(
            RESEARCH / "improvement_v65_maskclip_embeddings/protocol.json"
        ),
        "selection_before_any_v71_scoring": True,
        "grid": {
            "block": "aggregator768",
            "l2": 0.1,
            "paired": [0.25, 0.5, 0.75, 1.0, 1.5, 2.0],
        },
        "no_v6_examples_used_for_fitting_or_selection": True,
    }
    lock = HERE / "prelaunch_lock.json"
    if lock.exists():
        assert json.loads(lock.read_bytes()) == protocol
    else:
        lock.write_text(json.dumps(protocol, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
