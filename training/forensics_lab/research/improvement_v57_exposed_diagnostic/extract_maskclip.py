# Bootstrap local model paths or environment before importing dependencies.
# ruff: noqa: E402
"""Extract MaskCLIP features for transfer and calibration."""

import io
import json
import sys
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
MASKCLIP = HERE.parent / "improvement_v56_maskclip"
sys.path.insert(0, str(MASKCLIP))
from smoke import SHA, file_hash, load_model, predict, prepare_image

SOURCES = ("fresh_partial",)
CONDITIONS = ("original", "jpeg90", "jpeg85")


def main():
    torch.set_num_threads(4)
    model = load_model()
    manifests = [HERE.parent / name / "manifest.json" for name in SOURCES]
    rows = [r for path in manifests for r in json.loads(path.read_bytes())]
    assert len(rows) == 800 and len({r["id"] for r in rows}) == 800
    protocol = {
        "checkpoint_sha256": SHA,
        "manifest_sha256": [file_hash(p) for p in manifests],
        "loader_sha256": file_hash(MASKCLIP / "smoke.py"),
        "script_sha256": file_hash(Path(__file__)),
        "features": ["class_logit", "map_mean", "map_top1", "map_area50"],
    }
    target = HERE / "features.jsonl"
    protocol_path = HERE / "features_protocol.json"
    if protocol_path.exists():
        assert json.loads(protocol_path.read_bytes()) == protocol
    else:
        protocol_path.write_text(json.dumps(protocol, indent=2), encoding="utf-8")
    done = {}
    if target.exists():
        done = {
            (r["id"], r["condition"]): r
            for r in map(json.loads, target.read_bytes().splitlines())
        }
    with target.open("a", encoding="utf-8", buffering=1) as stream:
        for row in rows:
            path = Path(row["image"])
            assert file_hash(path) == row["sha256"]
            image = prepare_image(path.read_bytes()).image
            for condition in CONDITIONS:
                key = row["id"], condition
                if key in done:
                    assert done[key]["sha256"] == row["sha256"]
                    continue
                content = image
                if condition != "original":
                    buffer = io.BytesIO()
                    image.save(
                        buffer, "JPEG", quality=int(condition[4:]), subsampling=2
                    )
                    content = prepare_image(buffer.getvalue()).image
                score, mask = predict(model, content, 512)
                score = np.clip(score, 1e-8, 1 - 1e-8)
                flat = mask.ravel()
                count = len(flat) // 100
                vector = [
                    float(np.log(score / (1 - score))),
                    float(flat.mean()),
                    float(np.partition(flat, -count)[-count:].mean()),
                    float((flat >= 0.5).mean()),
                ]
                assert np.isfinite(vector).all()
                record = {
                    k: row[k]
                    for k in ("id", "group", "dataset", "label", "split", "sha256")
                }
                record.update(condition=condition, features=vector)
                stream.write(json.dumps(record) + "\n")
                done[key] = record
                if len(done) % 300 == 0:
                    print("cached", len(done), flush=True)
    assert len(done) == 2400
    (HERE / "features_verified.json").write_text(
        json.dumps({"count": len(done), "sha256": file_hash(target)}, indent=2)
    )
    print("MASKCLIP FEATURES COMPLETE", len(done), flush=True)


if __name__ == "__main__":
    main()
