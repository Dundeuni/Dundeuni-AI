# Bootstrap local model paths or environment before importing dependencies.
# ruff: noqa: E402
"""Cache frozen MaskCLIP spatial evidence without changing its original outputs."""

import hashlib
import io
import json
import math
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path[:0] = [str(ROOT / "research/improvement_v56_maskclip"), str(ROOT)]
from research.improvement_v65_maskclip_embeddings.extract import read, save, sha
from smoke import SHA, load_model, predict, prepare_image


def pooled_features(grid, probability):
    assert grid.shape == (1, 256, 32, 32)
    probabilities = F.adaptive_avg_pool2d(
        torch.as_tensor(probability, device=grid.device)[None, None], (32, 32)
    )
    indices = probabilities.flatten().topk(math.ceil(1024 * 0.01)).indices
    flat = grid.flatten(2)
    pooled = torch.cat(
        [flat.mean(-1), flat.std(-1, correction=0), flat[:, :, indices].mean(-1)], dim=1
    )[0]
    assert pooled.shape == (768,) and torch.isfinite(pooled).all()
    return pooled, probabilities[0, 0]


def main():
    torch.set_num_threads(4)
    research = HERE.parent
    sources = [
        research / name / "manifest.json"
        for name in (
            "improvement_v45_targeted_data",
            "improvement_v40_larger_dev",
            "fresh_partial",
            "improvement_v60_transfer_expansion",
        )
    ]
    rows = [r for path in sources for r in read(path)]
    assert len(rows) == 3300 and len({r["id"] for r in rows}) == 3300
    for name in ("fresh_partial_v5", "fresh_partial_v6", "fresh_partial_v7"):
        assert not {r["group"] for r in rows} & {
            r["group"] for r in read(research / name / "manifest.json")
        }
    auxiliaries = [
        research / name / "features.jsonl"
        for name in (
            "improvement_v56_maskclip",
            "improvement_v57_exposed_diagnostic",
            "improvement_v60_transfer_expansion",
        )
    ]
    references = {}
    for path in auxiliaries:
        for row in map(json.loads, path.read_bytes().splitlines()):
            key = row["id"], row["condition"]
            assert key not in references
            references[key] = np.array(row["features"][-4:], dtype=np.float64)
    assert len(references) == 9900
    protocol = {
        "manifests": {str(p.relative_to(ROOT)): sha(p) for p in sources},
        "reference_features": {str(p.relative_to(ROOT)): sha(p) for p in auxiliaries},
        "checkpoint_sha256": SHA,
        "extractor_sha256": sha(Path(__file__)),
        "inputs": 9900,
        "images": 3300,
        "tap": (
            "MaskCLIP aggregator.mask_decoder.predict inp"
            "ut, adaptive average pooled to256x32x32 FP32"
        ),
        "pooled": (
            "256 channel means +256 channel std(correction"
            "0) +256 means at top11 model-probability cells"
        ),
        "positive_ground_truth_used_in_features": False,
        "fresh5_6_7_excluded": True,
        "no_classifier_fitted": True,
    }
    lock = HERE / "protocol.json"
    if lock.exists():
        assert read(lock) == protocol, "Spatial extraction protocol changed"
    else:
        save(lock, protocol)
    folder = HERE / "vectors"
    folder.mkdir(exist_ok=True)
    path = HERE / "features.jsonl"
    records = (
        [json.loads(s) for s in path.read_bytes().splitlines()] if path.exists() else []
    )
    done = {(r["id"], r["condition"]): r for r in records}
    assert len(done) == len(records) and set(done) <= set(references)
    for record in records:
        assert sha(HERE / record["features"]) == record["features_sha256"]
    model = load_model()
    captured = {}

    def hook(module, args, output):
        features = args[0]
        assert (
            features.ndim == 4
            and features.shape[0:2] == (1, 256)
            and torch.isfinite(features).all()
        )
        captured["grid"] = F.adaptive_avg_pool2d(features, (32, 32)).detach()
        captured["logits"] = output.detach()

    handle = model.aggregator.mask_decoder.predict.register_forward_hook(hook)
    start = time.perf_counter()
    try:
        with path.open("a", encoding="utf-8", buffering=1) as stream:
            for row in rows:
                if all(
                    (row["id"], c) in done for c in ("original", "jpeg90", "jpeg85")
                ):
                    continue
                raw = Path(row["image"]).read_bytes()
                assert hashlib.sha256(raw).hexdigest() == row["sha256"]
                image = prepare_image(raw).image
                for condition in ("original", "jpeg90", "jpeg85"):
                    key = row["id"], condition
                    if key in done:
                        continue
                    content = raw
                    if condition != "original":
                        buffer = io.BytesIO()
                        image.save(
                            buffer, "JPEG", quality=int(condition[4:]), subsampling=2
                        )
                        content = buffer.getvalue()
                    captured.clear()
                    probability, mask = predict(
                        model, prepare_image(content).image, 512
                    )
                    grid = captured["grid"]
                    assert grid.dtype == torch.float32 and grid.shape == (
                        1,
                        256,
                        32,
                        32,
                    )
                    reconstructed = F.interpolate(
                        captured["logits"],
                        size=(512, 512),
                        mode="bilinear",
                        align_corners=True,
                    ).sigmoid()[0, 0]
                    map_error = float(
                        (reconstructed - torch.as_tensor(mask, device=grid.device))
                        .abs()
                        .max()
                    )
                    assert map_error <= 1e-7
                    p = np.clip(probability, 1e-8, 1 - 1e-8)
                    flat = mask.ravel()
                    n = len(flat) // 100
                    summary = np.array(
                        [
                            np.log(p / (1 - p)),
                            flat.mean(),
                            np.partition(flat, -n)[-n:].mean(),
                            (flat >= 0.5).mean(),
                        ]
                    )
                    old_error = float(np.abs(summary - references[key]).max())
                    assert old_error <= 1e-5, (key, old_error)
                    pooled, probability_grid = pooled_features(grid, mask)
                    target = folder / (
                        hashlib.sha256(
                            (row["id"] + "|" + condition).encode()
                        ).hexdigest()
                        + ".npz"
                    )
                    temporary = target.with_suffix(".tmp")
                    with temporary.open("wb") as stream_file:
                        np.savez(
                            stream_file,
                            spatial=grid[0].cpu().numpy(),
                            pooled=pooled.cpu().numpy(),
                            model_probability=probability_grid.cpu().numpy(),
                        )
                    temporary.replace(target)
                    record = {
                        k: row.get(k)
                        for k in (
                            "id",
                            "dataset",
                            "group",
                            "label",
                            "split",
                            "adaptation_role",
                        )
                    }
                    record.update(
                        condition=condition,
                        input_sha256=hashlib.sha256(content).hexdigest(),
                        features=str(target.relative_to(HERE)),
                        features_sha256=sha(target),
                        old_summary_error=old_error,
                        map_reconstruction_error=map_error,
                    )
                    stream.write(json.dumps(record) + "\n")
                    records.append(record)
                    done[key] = record
                    if len(done) % 25 == 0:
                        progress = {
                            "inputs": len(done),
                            "expected": 9900,
                            "seconds_this_run": time.perf_counter() - start,
                        }
                        save(HERE / "progress.json", progress)
                        print(json.dumps(progress), flush=True)
    finally:
        handle.remove()
    assert len(done) == 9900
    save(
        HERE / "verification.json",
        {
            "complete": True,
            "inputs": 9900,
            "features_sha256": sha(path),
            "protocol_sha256": sha(lock),
            "max_old_summary_error": max(r["old_summary_error"] for r in records),
            "max_map_reconstruction_error": max(
                r["map_reconstruction_error"] for r in records
            ),
        },
    )
    print("complete", len(done), flush=True)


if __name__ == "__main__":
    main()
