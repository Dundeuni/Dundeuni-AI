# Bootstrap local model paths or environment before importing dependencies.
# ruff: noqa: E402
"""Extract frozen features from a score-blind subset of exposed cohorts."""

import hashlib
import io
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
R = HERE.parent
sys.path.insert(0, str(R.parent))
sys.path.insert(0, str(R / "improvement_v56_maskclip"))
from combined import CombinedPartialDetector
from smoke import SHA, file_hash, predict, prepare_image

CONDITIONS = ("original", "jpeg90", "jpeg85")


def write(path, value):
    path.write_text(json.dumps(value, indent=2, allow_nan=False), encoding="utf-8")


def main():
    torch.set_num_threads(4)
    paths = [
        R / name / "manifest.json" for name in ("fresh_partial_v2", "fresh_partial_v4")
    ]
    rows = []
    for path in paths:
        source = json.loads(path.read_bytes())
        groups = defaultdict(list)
        for row in source:
            groups[row["dataset"], row["label"]].append(row)
        assert len(groups) == 4 and all(len(group) == 200 for group in groups.values())
        for group in groups.values():
            ordered = sorted(
                group,
                key=lambda r: hashlib.sha256(
                    ("transfer-expansion-v1:" + r["group"]).encode()
                ).hexdigest(),
            )
            for index, row in enumerate(ordered[:50]):
                role = "adaptation_train" if index < 35 else "adaptation_development"
                rows.append({**row, "adaptation_role": role})
    assert len(rows) == len({r["group"] for r in rows}) == 400
    manifest = HERE / "manifest.json"
    if manifest.exists():
        assert json.loads(manifest.read_bytes()) == rows
    else:
        write(manifest, rows)
    detector = CombinedPartialDetector()
    protocol = {
        "manifest_sha256": file_hash(manifest),
        "source_sha256": [file_hash(p) for p in paths],
        "script_sha256": file_hash(Path(__file__)),
        "fused": detector.base.provenance,
        "maskclip_sha256": SHA,
        "conditions": list(CONDITIONS),
        "sampling_uses_model_scores": False,
    }
    path = HERE / "protocol.json"
    if path.exists():
        assert json.loads(path.read_bytes()) == protocol
    else:
        write(path, protocol)
    output = HERE / "features.jsonl"
    done = {}
    if output.exists():
        records = [json.loads(line) for line in output.read_bytes().splitlines()]
        done = {(r["id"], r["condition"]): r for r in records}
        assert len(done) == len(records)
    with output.open("a", encoding="utf-8", buffering=1) as stream:
        for row in rows:
            raw = Path(row["image"]).read_bytes()
            assert hashlib.sha256(raw).hexdigest() == row["sha256"]
            image = prepare_image(raw).image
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
                fused = detector.base.predict(
                    content, return_maps=False, return_features=True
                )
                prob, mask = predict(detector.maskclip, content, 512)
                prob = np.clip(prob, 1e-8, 1 - 1e-8)
                flat = mask.ravel()
                count = len(flat) // 100
                base = np.r_[
                    fused["opensdi"]["features"],
                    fused["sofake"]["features"],
                    fused["opensdi"]["logit_margin"],
                    fused["sofake"]["logit_margin"],
                ].astype(np.float32)
                extra = [
                    float(np.log(prob / (1 - prob))),
                    float(flat.mean()),
                    float(np.partition(flat, -count)[-count:].mean()),
                    float((flat >= 0.5).mean()),
                ]
                vector = np.r_[base.astype(np.float64), extra]
                assert vector.shape == (1030,) and np.isfinite(vector).all()
                record = {
                    k: row[k]
                    for k in (
                        "id",
                        "dataset",
                        "label",
                        "group",
                        "sha256",
                        "adaptation_role",
                    )
                }
                record.update(condition=condition, features=vector.tolist())
                stream.write(json.dumps(record) + "\n")
                done[key] = record
                if len(done) % 50 == 0:
                    print(len(done), flush=True)
    assert len(done) == 1200
    write(
        HERE / "verification.json",
        {
            "count": len(done),
            "features_sha256": file_hash(output),
            "manifest_sha256": file_hash(manifest),
        },
    )
    print("TRANSFER FEATURES COMPLETE", len(done), flush=True)


if __name__ == "__main__":
    main()
