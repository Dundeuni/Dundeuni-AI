# Bootstrap local model paths or environment before importing dependencies.
# ruff: noqa: E402
"""Cache frozen MaskCLIP features for an exposed development expansion."""

import hashlib
import io
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path[:0] = [str(ROOT / "research/improvement_v56_maskclip"), str(ROOT)]
from research.improvement_v57_exposed_diagnostic.adapt import read, sha
from research.improvement_v74_spatial_features.extract import pooled_features
from smoke import SHA, load_model, predict, prepare_image


def save(name, value):
    path = HERE / name
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False), encoding="utf-8")
    temporary.replace(path)


def main():
    torch.set_num_threads(4)
    binding = read(HERE / "registration.json")
    assert binding["extractor_sha256"] == sha(Path(__file__))
    assert binding["manifest_sha256"] == sha(HERE / "manifest.json")
    assert binding["baseline_sha256"] == sha(HERE / "baseline.jsonl")
    assert binding["maskclip_checkpoint_sha256"] == SHA
    native = read(HERE / "manifest.json")
    reference_path = (
        HERE.parent / "improvement_v72_pair_confirmation/fresh_scores_cuda.jsonl"
    )
    assert binding["source_scores_sha256"] == sha(reference_path)
    references = {
        (r["id"], r["condition"]): r
        for r in map(json.loads, reference_path.read_bytes().splitlines())
    }
    folder = HERE / "vectors"
    folder.mkdir(exist_ok=True)
    path = HERE / "features.jsonl"
    records = (
        [json.loads(line) for line in path.read_bytes().splitlines()]
        if path.exists()
        else []
    )
    done = {(r["id"], r["condition"]) for r in records}
    assert len(done) == len(records) and done <= set(references)
    for record in records:
        assert sha(HERE / record["features"]) == record["features_sha256"]
    model = load_model()
    captured = {}

    def spatial(module, args, output):
        captured["grid"] = F.adaptive_avg_pool2d(args[0], (32, 32)).detach()
        captured["logits"] = output.detach()

    def capture(name):
        def hook(module, args, output):
            captured[name] = output.detach()

        return hook

    hooks = [
        model.aggregator.mask_decoder.predict.register_forward_hook(spatial),
        model.cls_aggregator.register_forward_hook(capture("aggregator")),
        model.clip.visual.register_forward_hook(capture("visual")),
    ]
    started = time.perf_counter()
    try:
        with path.open("a", encoding="utf-8", buffering=1) as stream:
            for row in native:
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
                    assert (
                        hashlib.sha256(content).hexdigest()
                        == references[key]["input_sha256"]
                    )
                    captured.clear()
                    probability, mask = predict(
                        model, prepare_image(content).image, 512
                    )
                    reconstructed = F.interpolate(
                        captured["logits"],
                        size=(512, 512),
                        mode="bilinear",
                        align_corners=True,
                    ).sigmoid()[0, 0]
                    error = float(
                        (reconstructed - torch.as_tensor(mask, device="cuda"))
                        .abs()
                        .max()
                    )
                    assert error == 0
                    marked_error = abs(
                        float((mask >= 0.5).mean())
                        - references[key]["normal_marked_fraction"]["maskclip"]
                    )
                    assert marked_error == 0
                    grid = captured["grid"]
                    pooled, probability_grid = pooled_features(grid, mask)
                    embedding = (
                        torch.cat(
                            [captured[name][0] for name in ("aggregator", "visual")]
                        )
                        .cpu()
                        .numpy()
                    )
                    assert embedding.shape == (1536,) and np.isfinite(embedding).all()
                    p = np.clip(probability, 1e-8, 1 - 1e-8)
                    flat = mask.ravel()
                    top = len(flat) // 100
                    summary = np.array(
                        [
                            np.log(p / (1 - p)),
                            flat.mean(),
                            np.partition(flat, -top)[-top:].mean(),
                            (flat >= 0.5).mean(),
                        ]
                    )
                    target = folder / (
                        hashlib.sha256(
                            (row["id"] + "|" + condition).encode()
                        ).hexdigest()
                        + ".npz"
                    )
                    temporary = target.with_suffix(".tmp")
                    with temporary.open("wb") as output:
                        np.savez(
                            output,
                            spatial=grid[0].cpu().numpy(),
                            pooled=pooled.cpu().numpy(),
                            model_probability=probability_grid.cpu().numpy(),
                            embedding=embedding,
                            summary=summary,
                        )
                    temporary.replace(target)
                    record = {
                        k: row[k] for k in ("id", "dataset", "group", "label", "split")
                    }
                    record.update(
                        condition=condition,
                        input_sha256=references[key]["input_sha256"],
                        features=str(target.relative_to(HERE)),
                        features_sha256=sha(target),
                        map_reconstruction_error=error,
                        old_marked_fraction_error=marked_error,
                    )
                    stream.write(json.dumps(record) + "\n")
                    records.append(record)
                    done.add(key)
                    if len(records) % 25 == 0:
                        progress = {
                            "inputs": len(records),
                            "expected": 2400,
                            "seconds": time.perf_counter() - started,
                        }
                        save("progress.json", progress)
                        print(json.dumps(progress), flush=True)
    finally:
        for hook in hooks:
            hook.remove()
    assert len(records) == 2400
    save(
        "verification.json",
        {
            "complete": True,
            "inputs": 2400,
            "features_sha256": sha(path),
            "registration_sha256": sha(HERE / "registration.json"),
            "max_map_reconstruction_error": max(
                r["map_reconstruction_error"] for r in records
            ),
            "max_old_marked_fraction_error": max(
                r["old_marked_fraction_error"] for r in records
            ),
            "exposed_development_only": True,
            "ground_truth_used_as_model_input": False,
        },
    )
    print(json.dumps(read(HERE / "verification.json")), flush=True)


if __name__ == "__main__":
    main()
