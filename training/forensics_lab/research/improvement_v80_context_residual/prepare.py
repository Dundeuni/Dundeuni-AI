# Bootstrap local model paths or environment before importing dependencies.
# ruff: noqa: E402
"""Verify and freeze 1536-dimensional contextual inputs before fitting."""

import json
import sys
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT))
from research.improvement_v57_exposed_diagnostic.adapt import read, sha
from research.improvement_v80_context_residual.head_network import ContextResidual


def main():
    old = HERE.parent / "improvement_v75_spatial_head"
    extra = HERE.parent / "improvement_v78_exposed_expansion"
    embedding = HERE.parent / "improvement_v65_maskclip_embeddings"
    spatial = HERE.parent / "improvement_v74_spatial_features"
    files = [
        HERE / "head_network.py",
        HERE / "train.py",
        HERE / "prepare.py",
        old / "baseline.jsonl",
        old / "baseline_verification.json",
        extra / "baseline.jsonl",
        extra / "registration.json",
        extra / "verification.json",
        embedding / "verification.json",
        spatial / "verification.json",
        HERE.parent / "scalar_head_selection.py",
        HERE.parent / "improvement_v71_pair_refinement/frozen.json",
    ]
    inputs = {str(p.relative_to(ROOT)): sha(p) for p in files}
    rows = [
        json.loads(line)
        for folder in (old, extra)
        for line in (folder / "baseline.jsonl").read_bytes().splitlines()
    ]
    assert (
        len(rows) == 12300 and len({(r["id"], r["condition"]) for r in rows}) == 12300
    )
    assert read(old / "baseline_verification.json")["baseline_sha256"] == sha(
        old / "baseline.jsonl"
    )
    assert read(extra / "registration.json")["baseline_sha256"] == sha(
        extra / "baseline.jsonl"
    )
    feature_path = HERE / "features.npy"
    receipt_path = HERE / "data_verification.json"
    if receipt_path.exists():
        receipt = read(receipt_path)
        assert receipt["inputs"] == inputs and receipt["features_sha256"] == sha(
            feature_path
        )
    else:
        lookups = {}
        for name, folder in [
            ("embedding", embedding),
            ("spatial", spatial),
            ("extra", extra),
        ]:
            proof = read(folder / "verification.json")
            assert proof["complete"] and proof["features_sha256"] == sha(
                folder / "features.jsonl"
            )
            lookups[name] = {
                (r["id"], r["condition"]): r
                for r in map(
                    json.loads, (folder / "features.jsonl").read_bytes().splitlines()
                )
            }
        vectors = []
        for i, row in enumerate(rows):
            key = row["id"], row["condition"]
            if row["origin_bucket"] == "exposed_v7":
                record = lookups["extra"][key]
                path = extra / record["features"]
                assert sha(path) == record["features_sha256"]
                with np.load(path, allow_pickle=False) as data:
                    cls, pooled = data["embedding"][:768], data["pooled"]
            else:
                record = lookups["embedding"][key]
                path = embedding / record["features"]
                assert sha(path) == record["features_sha256"]
                cls = np.load(path, allow_pickle=False)[:768]
                record = lookups["spatial"][key]
                path = spatial / record["features"]
                assert sha(path) == record["features_sha256"]
                with np.load(path, allow_pickle=False) as data:
                    pooled = data["pooled"]
            assert all(row[k] == record[k] for k in ("dataset", "group", "label"))
            vector = np.r_[cls, pooled].astype(np.float32)
            assert vector.shape == (1536,) and np.isfinite(vector).all()
            vectors.append(vector)
            if (i + 1) % 2000 == 0:
                print(json.dumps({"prepared": i + 1, "expected": 12300}), flush=True)
        with feature_path.open("wb") as output:
            np.save(output, np.stack(vectors), allow_pickle=False)
        receipt = {
            "complete": True,
            "inputs": inputs,
            "features_sha256": sha(feature_path),
            "rows": 12300,
        }
        receipt_path.write_text(json.dumps(receipt, indent=2), encoding="utf-8")
    row_path = HERE / "rows.jsonl"
    raw = "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows).encode(
        "utf-8"
    )
    if row_path.exists():
        assert row_path.read_bytes() == raw
    else:
        row_path.write_bytes(raw)
    torch.manual_seed(20261104)
    network = ContextResidual(16)
    x = torch.randn(6, 1536)
    offsets = torch.randn(6)
    assert torch.equal(network(x, offsets), offsets)
    network(x, offsets).sum().backward()
    assert all(
        p.grad is not None and torch.isfinite(p.grad).all()
        for p in network.parameters()
    )
    lock = {
        "inputs": inputs,
        "features_sha256": sha(feature_path),
        "rows_sha256": sha(row_path),
        "method": {
            "widths": [16, 32],
            "paired": [0.1, 1.0],
            "epochs": 100,
            "selection_epochs": [10, 25, 50, 100],
            "seed": 20261104,
            "learning_rate": 0.0003,
            "weight_decay": 0.01,
            "groups_per_batch": 64,
            "dropout": 0.2,
            "normalization_train_only": True,
            "weights": {"historical": 0.5, "adaptation": 0.25, "exposed_v7": 0.25},
            "selection_panels": "prior and exposed-v7 dataset/condition kept separate",
            "selection_targets": [0.15, 0.15],
            "final_targets": [0.2, 0.2],
            "comparison_labels_used_for_selection": False,
            "new_independent_evaluation": False,
        },
    }
    path = HERE / "prelaunch_lock.json"
    if path.exists():
        assert read(path) == lock
    else:
        path.write_text(json.dumps(lock, indent=2), encoding="utf-8")
    print(
        json.dumps(
            {
                "complete": True,
                "zero_correction_gradient_smoke": "passed",
                "lock_sha256": sha(path),
            }
        ),
        flush=True,
    )


if __name__ == "__main__":
    main()
