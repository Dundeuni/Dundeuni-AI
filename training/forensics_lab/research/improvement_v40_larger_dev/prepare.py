# Bootstrap local model paths or environment before importing dependencies.
# ruff: noqa: E402
"""Select an additional historical calibration cohort without reading model scores."""

import hashlib
import json
import sys
from collections import Counter
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1]))
from forensics.imaging import InputError, prepare_image
from research.improvement_v1.prepare import BASE, canonical_group, resolve


def read(path):
    return json.loads(path.read_bytes())


def digest(data):
    return hashlib.sha256(data).hexdigest()


def main():
    source = BASE / "runs/20261102_three_models_five_datasets/manifest.json"
    known_paths = [
        HERE.parent / name / "manifest.json"
        for name in (
            "improvement_v4_partial",
            "improvement_v13_expanded",
            "improvement_v29_matched_pairs",
            "fresh_partial",
        )
    ]
    known = [row for path in known_paths for row in read(path)]
    manual = BASE / "manual_exclusions.json"
    manual_rows = read(manual)
    groups = {row["group"] for row in known}
    groups.update(
        canonical_group(r["dataset"], r["group"]) for r in manual_rows if r.get("group")
    )
    raw_hashes = {row["sha256"] for row in known}
    raw_hashes.update(
        r[k] for r in manual_rows for k in ("source_sha256", "output_sha256")
    )
    pixels = {row["pixel_sha256"] for row in known}
    names = {
        "open": "OpenSDID",
        "so": "So-Fake-OOD-v3",
        "autosplice": "AutoSplice",
        "cocoglide": "CocoGlide",
        "brgen_coco": "BR-Gen",
    }
    counts = Counter()
    rows = []
    for row in sorted(
        read(source), key=lambda row: digest(("extra-dev-v1:" + row["id"]).encode())
    ):
        dataset = names.get(row["dataset"])
        if not dataset:
            continue
        if row["dataset"] in {"open", "so"} and row.get("split") != "evaluation":
            continue
        key = dataset, row["label"]
        if counts[key] == 40:
            continue
        group = canonical_group(
            dataset, row.get("group") or row.get("source_group") or row["id"]
        )
        if group in groups or row["image_sha256"] in raw_hashes:
            continue
        path = resolve(row["image"])
        raw = path.read_bytes()
        assert digest(raw) == row["image_sha256"]
        try:
            rgb = prepare_image(raw).image
        except InputError:
            continue
        pixel = digest(f"{rgb.width}:{rgb.height}:".encode() + rgb.tobytes())
        if pixel in pixels:
            continue
        rows.append(
            {
                "id": row["id"],
                "task": "manipulation",
                "dataset": dataset,
                "label": row["label"],
                "group": group,
                "image": str(path),
                "sha256": row["image_sha256"],
                "pixel_sha256": pixel,
                "generator": row.get("generator"),
                "split": "development",
            }
        )
        counts[key] += 1
        groups.add(group)
        raw_hashes.add(row["image_sha256"])
        pixels.add(pixel)
        if len(rows) == 400:
            break
    assert len(rows) == 400, counts
    manifest = HERE / "manifest.json"
    manifest.write_text(
        json.dumps(rows, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    protocol = {
        "manifest_sha256": digest(manifest.read_bytes()),
        "source_sha256": digest(source.read_bytes()),
        "excluded_manifests": {
            str(path): digest(path.read_bytes()) for path in known_paths + [manual]
        },
        "training_conditions": ["original", "jpeg90", "jpeg85"],
        "counts": {f"{d}|{y}": n for (d, y), n in counts.items()},
        "scope": "additional historical development, not independent confirmation",
    }
    (HERE / "protocol.json").write_text(
        json.dumps(protocol, indent=2), encoding="utf-8"
    )
    print(protocol["counts"])


if __name__ == "__main__":
    main()
