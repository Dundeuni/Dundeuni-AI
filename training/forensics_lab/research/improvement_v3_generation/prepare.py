# Bootstrap local model paths or environment before importing dependencies.
# ruff: noqa: E402
"""Prepare a new supervised training cohort, excluding all current evaluation groups."""

import hashlib
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

from PIL import Image, ImageOps

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT))
import os

from research.improvement_v1.prepare import digest, read, resolve

BASE = Path(os.environ.get("FORENSICS_DATA_ROOT", ROOT / "inputs")).resolve()
SEED = "rich-generation-head-v3"


def main():
    old = read(HERE.parent / "improvement_v1/manifest.json")
    evaluation = [r for r in old if r["task"] == "generation"]
    excluded_groups = {r["group"] for r in old}
    excluded_pixels = {r["pixel_sha256"] for r in old}
    source = BASE / "runs/20261102_cure_preprocess_ablation/input_manifest.json"
    strata = defaultdict(list)
    for row in read(source):
        if row["dataset"] not in {"aigi", "openfake", "wildrf"}:
            continue
        group = "generation:" + str(
            row.get("group_id", row.get("conservative_group_id", row["sha256"]))
        )
        if group in excluded_groups:
            continue
        if row["label"] == 1 and "recraft" in str(row.get("generator", "")).lower():
            continue
        r = {
            "id": row["image_id"],
            "image": str(resolve(row["path"])),
            "sha256": row["sha256"],
            "group": group,
            "dataset": row["dataset"],
            "label": row["label"],
            "task": "generation",
            "generator": row.get("generator", row.get("model_name")),
            "split": "training",
        }
        strata[(r["dataset"], r["label"])].append(r)
    training = []
    seen_groups = set(excluded_groups)
    seen_pixels = set(excluded_pixels)
    exclusions = []
    for key, pool in sorted(strata.items()):
        chosen = 0
        for row in sorted(
            pool, key=lambda r: hashlib.sha256((SEED + r["id"]).encode()).hexdigest()
        ):
            if row["group"] in seen_groups:
                continue
            p = Path(row["image"])
            if p.stat().st_size > 12 * 1024**2:
                exclusions.append(
                    {"id": row["id"], "reason": "existing API byte limit"}
                )
                continue
            assert digest(p) == row["sha256"]
            with Image.open(p) as im:
                rgb = ImageOps.exif_transpose(im).convert("RGB")
                if min(rgb.size) < 64 or rgb.width * rgb.height > 20_000_000:
                    exclusions.append(
                        {"id": row["id"], "reason": "existing API image support"}
                    )
                    continue
                pixel = hashlib.sha256(
                    f"{rgb.width}:{rgb.height}:".encode() + rgb.tobytes()
                ).hexdigest()
                if pixel in seen_pixels:
                    exclusions.append(
                        {"id": row["id"], "reason": "decoded-pixel overlap"}
                    )
                    continue
                row.update(pixel_sha256=pixel, width=rgb.width, height=rgb.height)
            seen_pixels.add(pixel)
            seen_groups.add(row["group"])
            training.append(row)
            chosen += 1
            if chosen == 200:
                break
        assert chosen == 200, (key, chosen)
    protocol = {
        "registered_before_training": True,
        "seed": SEED,
        "task": "whole-image generation detection",
        "base": (
            "original OwensLab commfor-model-384@60"
            "76002bf0d9dd37537f965ee2f06f826c333b61"
        ),
        "frozen_visual_encoder": True,
        "trainable": (
            "new regularized linear classifier over 384 pre-logit image features"
        ),
        "train_images": len(training),
        "training_conditions": ["original", "jpeg90", "jpeg85", "jpeg_seeded_60_95"],
        "training_feature_batch": 4,
        "evaluation_feature_batch": 1,
        "precision": "FP32",
        "calibration_images": sum(r["split"] == "development" for r in evaluation),
        "comparison_images": sum(r["split"] == "comparison" for r in evaluation),
        "calibration_conditions": ["original", "jpeg90", "jpeg85"],
        "l2_candidates": [0.0001, 0.001, 0.01, 0.1, 1.0],
        "selection": (
            "calibration only; worst FPR/FNR/F1 target "
            "violation then worst/mean FNR and mean FPR"
        ),
        "goals": {
            "fpr_max": 0.2,
            "fnr_max": 0.2,
            "image_f1_min": 0.8,
            "class_ratio": "1:1",
        },
        "normalization": "image-feature mean/std fit on training only",
        "heldout_generator_family_from_head_training": ["recraft"],
        "source_group_overlap_train_vs_eval": 0,
        "scope": (
            "historically observed corpus, group-disjoint head fitti"
            "ng/calibration/comparison; not independent service final"
        ),
        "exclusions": exclusions,
        "sources_sha256": {str(source): digest(source)},
        "counts": dict(Counter(f"{r['dataset']}|{r['label']}" for r in training)),
    }
    manifest = training + evaluation
    (HERE / "manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    protocol["manifest_sha256"] = digest(HERE / "manifest.json")
    (HERE / "protocol.json").write_text(
        json.dumps(protocol, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(
        json.dumps(
            {
                "training_images": len(training),
                "calibration_images": protocol["calibration_images"],
                "comparison_images": protocol["comparison_images"],
                "train_eval_group_overlap": 0,
                "training_counts": protocol["counts"],
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
