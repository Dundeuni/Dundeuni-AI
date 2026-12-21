# Bootstrap local model paths or environment before importing dependencies.
# ruff: noqa: E402
"""Reclassify a previously inspected cohort as development, never final test."""

import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

from scipy.special import expit

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT))
from research.improvement_v57_exposed_diagnostic.adapt import read, sha


def write(name, value):
    path = HERE / name
    raw = json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False).encode(
        "utf-8"
    )
    if path.exists():
        prior = json.loads(path.read_bytes())
        assert prior == value, {
            k: (prior.get(k), value.get(k))
            for k in set(prior) | set(value)
            if prior.get(k) != value.get(k)
        }
    else:
        path.write_bytes(raw)


def main():
    source = HERE.parent / "fresh_partial_v7"
    evaluation = HERE.parent / "improvement_v72_pair_confirmation"
    base = HERE.parent / "improvement_v71_pair_refinement/frozen.json"
    manifest = read(source / "manifest.json")
    receipt = read(evaluation / "fresh_verification.json")
    assert receipt["complete"] and receipt["inputs"] == 2400
    assert receipt["manifest_sha256"] == sha(source / "manifest.json")
    assert receipt["head_sha256"] == sha(base)
    assert receipt["scores_sha256"] == sha(evaluation / "fresh_scores_cuda.jsonl")
    readback = read(evaluation / "independent_readback.json")
    assert readback["independent_count_readback"] and readback["records"] == 2400
    previous = [
        json.loads(line)
        for line in (HERE.parent / "improvement_v75_spatial_head/baseline.jsonl")
        .read_bytes()
        .splitlines()
    ]
    assert not {r["group"] for r in manifest} & {r["group"] for r in previous}
    assert len(manifest) == len({r["group"] for r in manifest}) == 800
    seed = "dundeuni-exposed-v7-expansion-20261104"
    strata = defaultdict(list)
    for row in manifest:
        strata[row["dataset"], row["cohort"], row["label"]].append(row)
    assignments = {}
    import hashlib

    for _key, rows in sorted(strata.items()):
        ordered = sorted(
            rows, key=lambda r: hashlib.sha256((seed + r["group"]).encode()).hexdigest()
        )
        assert len(rows) % 4 == 0
        dev = len(rows) // 4
        for i, row in enumerate(ordered):
            assignments[row["id"]] = "development" if i < dev else "training"
    additions = [
        {
            **r,
            "original_split": r["split"],
            "split": assignments[r["id"]],
            "exposure_status": "previously inspected; now development only",
        }
        for r in manifest
    ]
    assert Counter(r["split"] for r in additions) == {
        "training": 600,
        "development": 200,
    }
    scores = [
        json.loads(line)
        for line in (evaluation / "fresh_scores_cuda.jsonl").read_bytes().splitlines()
    ]
    lookup = {(r["id"], r["condition"]): r for r in scores}
    threshold = read(base)["winner"]["selection"]["threshold"]
    baseline = []
    for row in additions:
        for condition in ("original", "jpeg90", "jpeg85"):
            original = lookup[row["id"], condition]
            assert all(original[k] == row[k] for k in ("dataset", "group", "label"))
            assert abs(float(expit(original["raw_logit"])) - original["score"]) < 1e-12
            assert original["decision"] == (
                "SUSPECTED" if original["score"] >= threshold else "NO_CLEAR_SIGNAL"
            )
            baseline.append(
                {
                    **{k: row[k] for k in ("id", "dataset", "group", "label", "split")},
                    "condition": condition,
                    "origin_bucket": "exposed_v7",
                    "base_logit": original["raw_logit"],
                    "base_score": original["score"],
                    "input_sha256": original["input_sha256"],
                }
            )
    assert len(baseline) == 2400 and len(lookup) == 2400
    write("manifest.json", additions)
    path = HERE / "baseline.jsonl"
    raw = "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in baseline).encode(
        "utf-8"
    )
    if path.exists():
        assert path.read_bytes() == raw
    else:
        path.write_bytes(raw)
    write(
        "registration.json",
        {
            "images": 800,
            "training_additions": 600,
            "development_additions": 200,
            "seed": seed,
            "stratification": (
                "dataset/cohort/class; SHA-seeded groups"
                ", 75/25 split; no score-based selection"
            ),
            "source_manifest_sha256": sha(source / "manifest.json"),
            "source_scores_sha256": sha(evaluation / "fresh_scores_cuda.jsonl"),
            "base_head_sha256": sha(base),
            "manifest_sha256": sha(HERE / "manifest.json"),
            "baseline_sha256": sha(path),
            "extractor_sha256": sha(HERE / "extract.py"),
            "maskclip_checkpoint_sha256": "481c8bd16077f942efec2901f93c1bc7008f6992402a1ab69fda2652408ca90f",  # noqa: E501
            "role": (
                "EXPOSED development only; all 800 groups ex"
                "cluded from future independent confirmation"
            ),
            "other_splits_unchanged": True,
            "fresh_final_metrics_claimed": False,
        },
    )
    print(json.dumps(read(HERE / "registration.json")), flush=True)


if __name__ == "__main__":
    main()
