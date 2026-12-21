# Bootstrap local model paths or environment before importing dependencies.
# ruff: noqa: E402
"""Cache frozen pre-classifier features; no labels enter image inference."""

import hashlib
import io
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
from torchvision import transforms

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT))
from forensics.detectors import GenerationDetector
from forensics.imaging import prepare_image


def main():
    torch.set_num_threads(4)
    assert torch.cuda.is_available()
    protocol = json.loads((HERE / "protocol.json").read_text(encoding="utf-8"))
    assert (
        hashlib.sha256((HERE / "manifest.json").read_bytes()).hexdigest()
        == protocol["manifest_sha256"]
    )
    rows = json.loads((HERE / "manifest.json").read_text(encoding="utf-8"))
    detector = GenerationDetector("cuda")
    output = HERE / "features"
    output.mkdir(exist_ok=True)
    entries = []
    done = 0
    start = time.perf_counter()
    torch.cuda.reset_peak_memory_stats()
    pending = []

    def flush():
        nonlocal done
        if not pending:
            return
        tensors = torch.stack([p[0] for p in pending]).to("cuda")
        with torch.inference_mode():
            features = detector.model.forward_head(
                detector.model.forward_features(tensors), pre_logits=True
            )
        if not torch.isfinite(features).all():
            raise RuntimeError("Non-finite frozen image features")
        values = features.float().cpu().numpy()
        for (_tensor, record, path), value in zip(pending, values):
            np.save(path, value, allow_pickle=False)
            entries.append(record)
            done += 1
        pending.clear()

    for row in rows:
        raw = Path(row["image"]).read_bytes()
        assert hashlib.sha256(raw).hexdigest() == row["sha256"]
        image = prepare_image(raw).image
        conditions = (
            protocol["training_conditions"]
            if row["split"] == "training"
            else protocol["calibration_conditions"]
        )
        for condition in conditions:
            key = hashlib.sha256((row["id"] + "|" + condition).encode()).hexdigest()
            path = output / (key + ".npy")
            record = {
                k: row[k]
                for k in ["id", "dataset", "label", "group", "split", "generator"]
            }
            record.update(condition=condition, features=str(path.relative_to(HERE)))
            if path.exists():
                entries.append(record)
                done += 1
                continue
            content = image
            if condition != "original":
                quality = (
                    (
                        60
                        + int(hashlib.sha256(row["group"].encode()).hexdigest(), 16)
                        % 36
                    )
                    if condition == "jpeg_seeded_60_95"
                    else int(condition.removeprefix("jpeg"))
                )
                buffer = io.BytesIO()
                image.save(buffer, "JPEG", quality=quality, subsampling=2)
                content = prepare_image(buffer.getvalue()).image
                record["jpeg_quality"] = quality
            tensor = detector.tensorize(
                transforms.CenterCrop(384)(detector.resize(content))
            )
            pending.append((tensor, record, path))
            limit = (
                protocol["training_feature_batch"]
                if row["split"] == "training"
                else protocol["evaluation_feature_batch"]
            )
            if len(pending) >= limit:
                flush()
            if done % 100 == 0:
                progress = {
                    "cached_inputs": done,
                    "seconds": round(time.perf_counter() - start, 1),
                }
                (HERE / "progress.json").write_text(
                    json.dumps(progress), encoding="utf-8"
                )
                print(json.dumps(progress), flush=True)
        if row["split"] != "training":
            flush()
    flush()
    expected = (
        protocol["train_images"] * 4
        + (protocol["calibration_images"] + protocol["comparison_images"]) * 3
    )
    assert (
        len(entries) == expected
        and len({(r["id"], r["condition"]) for r in entries}) == expected
    )
    (HERE / "feature_manifest.json").write_text(
        json.dumps(entries, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    (HERE / "extraction_verification.json").write_text(
        json.dumps(
            {
                "complete": True,
                "feature_inputs": expected,
                "visual_encoder_updated": False,
                "seconds": time.perf_counter() - start,
                "peak_allocated_gpu_mib": torch.cuda.max_memory_allocated() / 1024**2,
                "manifest_sha256": protocol["manifest_sha256"],
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    print("FEATURE EXTRACTION COMPLETE", expected, flush=True)


if __name__ == "__main__":
    main()
