# Bootstrap local model paths or environment before importing dependencies.
# ruff: noqa: E402
"""Frozen FUSED image representations; serial GPU, resumable per input."""

import hashlib
import io
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1]))
from forensics.fused_detector import FusedDetector
from forensics.imaging import prepare_image
from PIL import Image


def main(output_dir=HERE, reuse_cache=False):
    source_dir = Path(__file__).resolve().parent
    HERE = output_dir
    torch.set_num_threads(4)
    assert torch.cuda.is_available()
    protocol = json.loads((HERE / "protocol.json").read_text(encoding="utf-8"))
    assert (
        hashlib.sha256((HERE / "manifest.json").read_bytes()).hexdigest()
        == protocol["manifest_sha256"]
    )
    rows = json.loads((HERE / "manifest.json").read_text(encoding="utf-8"))
    output = HERE / "features"
    output.mkdir(exist_ok=True)
    detector = FusedDetector("cuda")
    (HERE / "model_provenance.json").write_text(
        json.dumps(detector.provenance, indent=2), encoding="utf-8"
    )
    cached_rows = {}
    if reuse_cache:

        def load(name):
            return json.loads((source_dir / name).read_text(encoding="utf-8"))

        assert detector.provenance == load("model_provenance.json")
        old_images = {r["id"]: r for r in load("manifest.json")}
        for record in load("feature_manifest.json"):
            cached_rows[record["id"], record["condition"]] = record
    entries = []
    start = time.perf_counter()
    torch.cuda.reset_peak_memory_stats()
    parity = None
    for row in rows:
        raw = Path(row["image"]).read_bytes()
        assert hashlib.sha256(raw).hexdigest() == row["sha256"]
        image = prepare_image(raw).image
        for condition in protocol["training_conditions"]:
            key = hashlib.sha256(
                (
                    protocol["manifest_sha256"] + "|" + row["id"] + "|" + condition
                ).encode()
            ).hexdigest()
            path = output / (key + ".npy")
            record = {
                k: row.get(k)
                for k in ["id", "dataset", "label", "group", "split", "generator"]
            }
            record.update(condition=condition, features=str(path.relative_to(HERE)))
            cached = cached_rows.get((row["id"], condition))
            if cached is not None:
                assert old_images[row["id"]] == row
                cached_path = source_dir / cached["features"]
                vector = np.load(cached_path, allow_pickle=False)
                assert (
                    vector.shape == (1026,)
                    and vector.dtype == np.float32
                    and np.isfinite(vector).all()
                )
                record["features"] = str(cached_path)
            elif not path.exists():
                content = image
                if condition != "original":
                    jpeg_condition = condition.removeprefix("resize512_")
                    if condition != jpeg_condition:
                        content = image.resize((512, 512), Image.Resampling.BILINEAR)
                    buffer = io.BytesIO()
                    content.save(
                        buffer,
                        "JPEG",
                        quality=int(jpeg_condition.removeprefix("jpeg")),
                        subsampling=2,
                    )
                    content = prepare_image(buffer.getvalue()).image
                result = detector.predict(
                    content, return_maps=False, return_features=True
                )
                vector = np.r_[
                    result["opensdi"]["features"],
                    result["sofake"]["features"],
                    result["opensdi"]["logit_margin"],
                    result["sofake"]["logit_margin"],
                ].astype("float32")
                assert vector.shape == (1026,) and np.isfinite(vector).all()
                if parity is None:
                    ordinary = detector.predict(content, return_maps=False)
                    parity = {
                        k: abs(ordinary[k]["score"] - result[k]["score"])
                        for k in ordinary
                    }
                    assert max(parity.values()) == 0, parity
                    (HERE / "feature_hook_parity.json").write_text(
                        json.dumps(
                            {"absolute_score_difference": parity, "exact": True}
                        ),
                        encoding="utf-8",
                    )
                np.save(path, vector, allow_pickle=False)
            entries.append(record)
            if len(entries) % 50 == 0:
                progress = {
                    "cached_inputs": len(entries),
                    "expected": len(rows) * len(protocol["training_conditions"]),
                    "seconds": round(time.perf_counter() - start, 1),
                }
                (HERE / "progress.json").write_text(
                    json.dumps(progress), encoding="utf-8"
                )
                print(json.dumps(progress), flush=True)
    assert len(entries) == len(rows) * len(protocol["training_conditions"]) and len(
        {(r["id"], r["condition"]) for r in entries}
    ) == len(entries)
    (HERE / "feature_manifest.json").write_text(
        json.dumps(entries, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    (HERE / "extraction_verification.json").write_text(
        json.dumps(
            {
                "complete": True,
                "feature_inputs": len(entries),
                "manifest_sha256": protocol["manifest_sha256"],
                "seconds": time.perf_counter() - start,
                "peak_allocated_gpu_mib": torch.cuda.max_memory_allocated() / 1024**2,
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    print("FEATURE EXTRACTION COMPLETE", len(entries), flush=True)


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument(
        "dataset",
        choices=(
            "improvement_v40_larger_dev",
            "improvement_v45_targeted_data",
            "improvement_v57_exposed_diagnostic",
        ),
    )
    main(HERE.parent / parser.parse_args().dataset)
