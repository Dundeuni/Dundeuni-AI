# Bootstrap local model paths or environment before importing dependencies.
# ruff: noqa: E402
"""Select historical So-Fake-OOD transfer data disjoint from all reserved splits."""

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
    prior = HERE.parent / "improvement_v41_so_transfer"
    base = read(prior / "manifest.json")
    excluded = [
        HERE.parent / name / "manifest.json"
        for name in (
            "improvement_v4_partial",
            "improvement_v13_expanded",
            "improvement_v29_matched_pairs",
            "improvement_v40_larger_dev",
            "improvement_v41_so_transfer",
            "fresh_partial",
        )
    ]
    reserved = [r for path in excluded for r in read(path)]
    manual = BASE / "manual_exclusions.json"
    exposed = read(manual)
    groups = {r["group"] for r in reserved}
    groups.update(
        canonical_group(r["dataset"], r["group"]) for r in exposed if r.get("group")
    )
    hashes = {r["sha256"] for r in reserved}
    hashes.update(r[k] for r in exposed for k in ("source_sha256", "output_sha256"))
    pixels = {r["pixel_sha256"] for r in reserved}
    source = BASE / "runs/20261102_three_models_five_datasets/manifest.json"
    names = {"open": "OpenSDID", "cocoglide": "CocoGlide", "brgen_coco": "BR-Gen"}
    targets = {
        ("open", 0): 20,
        ("open", 1): 20,
        ("cocoglide", 0): 20,
        ("brgen_coco", 0): 20,
    }
    candidates = [
        r
        for r in read(source)
        if (r["dataset"], r["label"]) in targets
        and (r["dataset"] != "open" or r.get("split") == "evaluation")
    ]
    counts = Counter()
    added = []
    for r in sorted(
        candidates, key=lambda r: digest(("targeted-transfer-v1:" + r["id"]).encode())
    ):
        label = r["label"]
        key = r["dataset"], label
        if counts[key] >= targets[key]:
            continue
        group = canonical_group(
            names[r["dataset"]], r.get("group") or r["source_group"]
        )
        if group in groups or r["image_sha256"] in hashes:
            continue
        path = resolve(r["image"])
        raw = path.read_bytes()
        assert digest(raw) == r["image_sha256"]
        try:
            rgb = prepare_image(raw).image
        except InputError:
            continue
        pixel = digest(f"{rgb.width}:{rgb.height}:".encode() + rgb.tobytes())
        if pixel in pixels:
            continue
        added.append(
            {
                "id": r["id"],
                "dataset": names[r["dataset"]],
                "label": label,
                "group": group,
                "image": str(path),
                "sha256": r["image_sha256"],
                "pixel_sha256": pixel,
                "generator": r.get("generator"),
                "split": "training",
            }
        )
        groups.add(group)
        hashes.add(r["image_sha256"])
        pixels.add(pixel)
        counts[key] += 1
    assert counts == targets, counts
    target = HERE / "manifest.json"
    target.write_text(
        json.dumps(base + added, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    protocol = read(prior / "protocol.json")
    protocol.update(
        train_images=1400,
        manifest_sha256=digest(target.read_bytes()),
        scope=(
            "historical targeted transfer; same-domain evaluation; independent samples"
        ),
        transfer_source_sha256=digest(source.read_bytes()),
        excluded_manifest_sha256={
            str(p): digest(p.read_bytes()) for p in excluded + [manual]
        },
    )
    (HERE / "protocol.json").write_text(
        json.dumps(protocol, indent=2), encoding="utf-8"
    )
    (HERE / "localization_protocol.json").write_bytes(
        (prior / "localization_protocol.json").read_bytes()
    )
    print(counts)


if __name__ == "__main__":
    main()
