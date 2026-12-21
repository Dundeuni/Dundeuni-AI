# Bootstrap local model paths or environment before importing dependencies.
# ruff: noqa: E402
"""Cache frozen MaskCLIP embeddings, verifying unchanged image/map summary outputs."""

import hashlib
import io
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path[:0] = [str(ROOT / "research/improvement_v56_maskclip"), str(ROOT)]
from smoke import SHA, load_model, predict, prepare_image


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read(path):
    return json.loads(path.read_bytes())


def save(path, value):
    temp = path.with_suffix(path.suffix + ".tmp")
    temp.write_text(json.dumps(value, indent=2), encoding="utf-8")
    temp.replace(path)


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
    manifests = [r for path in sources for r in read(path)]
    assert len(manifests) == 3300 and len({r["id"] for r in manifests}) == 3300
    exposed = read(research / "fresh_partial_v5/manifest.json")
    assert not {r["group"] for r in manifests} & {r["group"] for r in exposed}
    auxiliaries = [
        research / name / "features.jsonl"
        for name in (
            "improvement_v56_maskclip",
            "improvement_v57_exposed_diagnostic",
            "improvement_v60_transfer_expansion",
        )
    ]
    reference = {}
    for path in auxiliaries:
        for row in map(json.loads, path.read_bytes().splitlines()):
            key = row["id"], row["condition"]
            assert key not in reference
            reference[key] = np.asarray(row["features"][-4:], dtype=np.float64)
    expected = {
        (r["id"], c) for r in manifests for c in ("original", "jpeg90", "jpeg85")
    }
    assert set(reference) == expected and len(expected) == 9900
    protocol = {
        "manifests": {str(p.relative_to(ROOT)): sha(p) for p in sources},
        "reference_features": {str(p.relative_to(ROOT)): sha(p) for p in auxiliaries},
        "maskclip_checkpoint_sha256": SHA,
        "extractor_sha256": sha(Path(__file__)),
        "conditions": ["original", "jpeg90", "jpeg85"],
        "images": 3300,
        "inputs": 9900,
        "features": (
            "768 CLS aggregator output plus 768 CLIP visual projected embedding, frozen"
        ),
        "fresh_v5_excluded": True,
        "no_classifier_fitted": True,
        "precision": "FP32",
    }
    lock = HERE / "protocol.json"
    if lock.exists():
        assert read(lock) == protocol, "Extraction protocol changed"
    else:
        save(lock, protocol)
    cache = HERE / "vectors"
    cache.mkdir(exist_ok=True)
    output = HERE / "features.jsonl"
    records = (
        [json.loads(line) for line in output.read_bytes().splitlines()]
        if output.exists()
        else []
    )
    done = {(r["id"], r["condition"]): r for r in records}
    assert len(done) == len(records) and set(done) <= expected
    for record in records:
        assert sha(HERE / record["features"]) == record["features_sha256"]
    model = load_model()
    capture = {}

    def capture_output(name):
        def hook(module, args, result):
            capture[name] = result.detach()

        return hook

    hooks = [
        model.cls_aggregator.register_forward_hook(capture_output("aggregator")),
        model.clip.visual.register_forward_hook(capture_output("visual")),
    ]
    start = time.perf_counter()
    try:
        with output.open("a", encoding="utf-8", buffering=1) as stream:
            for row in manifests:
                if all((row["id"], c) in done for c in protocol["conditions"]):
                    continue
                raw = Path(row["image"]).read_bytes()
                assert hashlib.sha256(raw).hexdigest() == row["sha256"]
                image = prepare_image(raw).image
                for condition in protocol["conditions"]:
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
                    prepared = prepare_image(content)
                    capture.clear()
                    probability, mask = predict(model, prepared.image, 512)
                    assert set(capture) == {"aggregator", "visual"}
                    assert all(
                        v.shape == (1, 768) and torch.isfinite(v).all()
                        for v in capture.values()
                    )
                    assert all(v.dtype == torch.float32 for v in capture.values())
                    vector = (
                        torch.cat([capture[k][0] for k in ("aggregator", "visual")])
                        .cpu()
                        .numpy()
                    )
                    assert vector.shape == (1536,) and np.isfinite(vector).all()
                    p = np.clip(probability, 1e-8, 1 - 1e-8)
                    flat = mask.ravel()
                    n = len(flat) // 100
                    summary = np.array(
                        [
                            float(np.log(p / (1 - p))),
                            float(flat.mean()),
                            float(np.partition(flat, -n)[-n:].mean()),
                            float((flat >= 0.5).mean()),
                        ]
                    )
                    error = float(np.abs(summary - reference[key]).max())
                    assert error <= 1e-5, (key, error, summary, reference[key])
                    path = cache / (
                        hashlib.sha256(
                            (row["id"] + "|" + condition).encode()
                        ).hexdigest()
                        + ".npy"
                    )
                    temporary = path.with_suffix(".tmp")
                    with temporary.open("wb") as file:
                        np.save(file, vector, allow_pickle=False)
                    temporary.replace(path)
                    record = {
                        k: row.get(k)
                        for k in (
                            "id",
                            "dataset",
                            "label",
                            "group",
                            "split",
                            "adaptation_role",
                        )
                    }
                    record.update(
                        condition=condition,
                        input_sha256=hashlib.sha256(content).hexdigest(),
                        features=str(path.relative_to(HERE)),
                        features_sha256=sha(path),
                        old_summary_max_abs_error=error,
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
        for hook in hooks:
            hook.remove()
    assert len(done) == 9900
    save(
        HERE / "verification.json",
        {
            "complete": True,
            "inputs": 9900,
            "features_sha256": sha(output),
            "protocol_sha256": sha(lock),
            "max_old_summary_error": max(
                r["old_summary_max_abs_error"] for r in records
            ),
        },
    )
    print("complete", len(done), flush=True)


if __name__ == "__main__":
    main()
