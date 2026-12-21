# Bootstrap local model paths or environment before importing dependencies.
# ruff: noqa: E402
"""Replay the immutable V71 classifier on the established train/development splits."""

import json
import sys
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT.parents[1]))
from research.improvement_v57_exposed_diagnostic.adapt import (
    EXTRA,
    HIST,
    MASKCLIP,
    combine,
    load_features,
    read,
    sha,
)

from recheck_runtime.combined_partial import CombinedPartialDetector as BaseHead
from recheck_runtime.embedding_partial import EmbeddingPartialDetector

RESEARCH = HERE.parent
MODEL = RESEARCH / "improvement_v71_pair_refinement"
EMBED = RESEARCH / "improvement_v65_maskclip_embeddings"
DIAG = RESEARCH / "improvement_v57_exposed_diagnostic"
EXPAND = RESEARCH / "improvement_v60_transfer_expansion"


def main():
    torch.set_num_threads(4)
    original = read(HIST / "feature_manifest.json")
    extra = read(EXTRA / "feature_manifest.json")
    prior = read(DIAG / "feature_manifest.json")
    role = {r["id"]: r["role"] for r in read(DIAG / "split_lock.json")["rows"]}
    added = [
        json.loads(s) for s in (EXPAND / "features.jsonl").read_bytes().splitlines()
    ]
    assert (
        sha(EXPAND / "features.jsonl")
        == read(EXPAND / "verification.json")["features_sha256"]
    )
    groups = [
        (
            "training",
            "historical",
            HIST,
            [r for r in original if r["split"] == "training"],
        ),
        (
            "training",
            "adaptation",
            DIAG,
            [r for r in prior if role[r["id"]] == "adaptation_train"],
        ),
        (
            "training",
            "adaptation",
            None,
            [r for r in added if r["adaptation_role"] == "adaptation_train"],
        ),
        (
            "development",
            "historical",
            HIST,
            [r for r in original if r["split"] == "development"],
        ),
        ("development", "historical", EXTRA, extra),
        (
            "development",
            "adaptation",
            DIAG,
            [r for r in prior if role[r["id"]] == "adaptation_development"],
        ),
        (
            "development",
            "adaptation",
            None,
            [r for r in added if r["adaptation_role"] == "adaptation_development"],
        ),
        (
            "comparison",
            "historical",
            HIST,
            [r for r in original if r["split"] == "comparison"],
        ),
    ]
    split_groups = {
        split: {r["group"] for s, _, _, rows in groups if s == split for r in rows}
        for split in ("training", "development", "comparison")
    }
    assert all(
        not split_groups[a] & split_groups[b]
        for a, b in [
            ("training", "development"),
            ("training", "comparison"),
            ("development", "comparison"),
        ]
    )
    for name in ("fresh_partial_v5", "fresh_partial_v6", "fresh_partial_v7"):
        assert not set.union(*split_groups.values()) & {
            r["group"] for r in read(RESEARCH / name / "manifest.json")
        }
    saved = read(MODEL / "frozen.json")
    lower_path = ROOT / saved["base_head_path"]
    assert sha(lower_path) == saved["base_head_sha256"]
    lower = BaseHead.__new__(BaseHead)
    lower.initialize_head(read(lower_path))
    model = EmbeddingPartialDetector.__new__(EmbeddingPartialDetector)
    model.initialize_head(saved)
    receipt = read(EMBED / "verification.json")
    assert receipt["features_sha256"] == sha(EMBED / "features.jsonl")
    embeddings = {
        (r["id"], r["condition"]): r
        for r in map(json.loads, (EMBED / "features.jsonl").read_bytes().splitlines())
    }
    old_aux, new_aux = load_features(MASKCLIP), load_features(DIAG)
    records = []
    for split, bucket, folder, rows in groups:
        features = (
            np.asarray([r["features"] for r in rows])
            if folder is None
            else combine(folder, rows, new_aux if folder == DIAG else old_aux)
        )
        for row, vector in zip(rows, features):
            record = embeddings[row["id"], row["condition"]]
            path = EMBED / record["features"]
            assert sha(path) == record["features_sha256"]
            embedding = np.load(path, allow_pickle=False)
            value, score = model.score_embedding(
                lower.score_features(vector)[0], embedding
            )
            payload = {k: v for k, v in row.items() if k != "features"}
            payload.update(
                split=split, origin_bucket=bucket, base_logit=value, base_score=score
            )
            records.append(payload)
    assert len(records) == len({(r["id"], r["condition"]) for r in records}) == 9900
    counts = {s: sum(r["split"] == s for r in records) for s in split_groups}
    assert counts == {"training": 6480, "development": 2820, "comparison": 600}
    cutoff = model.threshold
    destination = HERE / "baseline.jsonl"
    raw = "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in records).encode(
        "utf-8"
    )
    if destination.exists():
        assert destination.read_bytes() == raw, "Existing baseline replay differs"
    else:
        destination.write_bytes(raw)
    verified = {
        "complete": True,
        "inputs": 9900,
        "role_counts": counts,
        "baseline_sha256": sha(destination),
        "head_sha256": sha(MODEL / "frozen.json"),
        "base_head_sha256": saved["base_head_sha256"],
        "embedding_features_sha256": receipt["features_sha256"],
        "threshold": cutoff,
        "split_lock_sha256": sha(DIAG / "split_lock.json"),
        "expansion_sha256": sha(EXPAND / "manifest.json"),
    }
    (HERE / "baseline_verification.json").write_text(
        json.dumps(verified, indent=2), encoding="utf-8"
    )
    print(json.dumps(verified), flush=True)


if __name__ == "__main__":
    main()
