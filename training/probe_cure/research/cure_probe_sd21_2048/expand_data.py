"""Retain original pools; add CF/OpenFake and COCO without protected overlap."""

import collections
import concurrent.futures
import random

import requests
from common import RUN_DIR, D, P, local, read, save, sha, time
from PIL import Image
from prepare import phash, pixel

PREV = P / "runs/20261018_cure_probe_sd21_512"
OLD_DATA = P / "data/cure_probe_sd21_512"


def main():
    if (RUN_DIR / "data_ready.json").exists():
        return
    protected = []
    for n in ["validation", "calibration", "evaluation"]:
        protected += [
            r
            for r in read(P / f"runs/20261010_probe_cure/{n}_manifest.json")["rows"]
            if r["condition"] == "original"
        ]
    hs = []
    pxs = set()
    shas = set()
    groups = {r["group_id"] for r in protected if r.get("group_id")}

    def inspect(r):
        path = local(r["path"])
        assert sha(path) == r["sha256"], path
        with Image.open(path) as im:
            return phash(im), pixel(im)

    for i, r in enumerate(protected):
        h, px = inspect(r)
        hs.append(h)
        pxs.add(px)
        shas.add(r["sha256"])
        if i % 500 == 0:
            print("protected audit", i, "/", len(protected), flush=True)
            save(
                "state.json",
                {
                    "phase": "data_preparation_protected_audit",
                    "done": i,
                    "total": len(protected),
                },
            )

    def accept(r, strict=True):
        h, px = inspect(r)
        reason = (
            "sha"
            if r["sha256"] in shas
            else "pixel"
            if px in pxs
            else "group"
            if r.get("group_id") and r["group_id"] in groups
            else "phash_le6"
            if any((h ^ q).bit_count() <= 6 for q in hs)
            else None
        )
        if strict and reason:
            return reason
        hs.append(h)
        pxs.add(px)
        shas.add(r["sha256"])
        r.update(phash64=f"{h:016x}", decoded_rgb8_pixel_sha256=px)
        return None

    old = read(PREV / "original_train_manifest.json")
    assert len(old) == 1024
    # The old 1024 were protected-audited previously; allow within-training near scenes.
    for r in old:
        h, px = inspect(r)
        assert (
            r["sha256"] not in shas
            and px not in pxs
            and not any((h ^ q).bit_count() <= 6 for q in hs[: len(protected)])
        )
        hs.append(h)
        pxs.add(px)
        shas.add(r["sha256"])
    # Reserve retained COCO before selecting additional old-dataset images.
    for r in read(PREV / "prompt_manifest.json"):
        h, px = inspect(r)
        hs.append(h)
        pxs.add(px)
        shas.add(r["sha256"])
    candidates = [
        r
        for r in read(P / "runs/20261016_gapl_screen_finetune/train_manifest.json")[
            "rows"
        ]
        if r["dataset"]
        in ["OwensLab/CommunityForensics-Small", "ComplexDataLab/OpenFake"]
    ]
    random.Random(20261018).shuffle(candidates)
    counts = collections.Counter(r["label"] for r in old)
    rejected = []
    for r in candidates:
        if min(counts.values()) >= 2048:
            break
        if counts[r["label"]] >= 2048 or r["sha256"] in shas:
            continue
        reason = accept(r)
        if reason:
            rejected.append({"sha256": r["sha256"], "reason": reason})
            continue
        old.append(r)
        counts[r["label"]] += 1
    assert counts[0] == counts[1] == 2048, counts
    save("original_train_manifest.json", old)
    print("existing datasets selected", dict(counts), flush=True)
    real = read(PREV / "prompt_manifest.json")
    assert len(real) == 512
    for r in real:
        h, px = inspect(r)
        assert r["sha256"] not in {x["sha256"] for x in old}
        hs.append(h)
        pxs.add(px)
        shas.add(r["sha256"])
    annotations = read(OLD_DATA / "captions_train2014.json")
    images = {r["id"]: r for r in annotations["images"]}
    seen = {r["coco_id"] for r in real}
    pending = []
    for a in annotations["annotations"]:
        if a["image_id"] in seen:
            continue
        seen.add(a["image_id"])
        im = images[a["image_id"]]
        pending.append(
            {
                "coco_id": im["id"],
                "file_name": im["file_name"],
                "caption_id": a["id"],
                "prompt": a["caption"],
                "label": 0,
            }
        )
    (D / "real").mkdir(exist_ok=True)
    (D / "generated").mkdir(exist_ok=True)

    def acquire(r):
        prev = OLD_DATA / "real" / r["file_name"]
        path = prev if prev.exists() else D / "real" / r["file_name"]
        if not path.exists():
            for attempt in range(3):
                try:
                    res = requests.get(
                        "https://s3.amazonaws.com/images.cocodataset.org/train2014/"
                        + r["file_name"],
                        timeout=90,
                    )
                    res.raise_for_status()
                    tmp = path.with_suffix(".partial")
                    tmp.write_bytes(res.content)
                    tmp.replace(path)
                    break
                except requests.RequestException:
                    if attempt == 2:
                        raise
                    time.sleep(2)
        with Image.open(path) as im:
            im.verify()
        return {**r, "path": str(path), "sha256": sha(path)}

    with concurrent.futures.ThreadPoolExecutor(max_workers=6) as pool:
        for offset in range(0, len(pending), 32):
            for r in pool.map(acquire, pending[offset : offset + 32]):
                if len(real) >= 2048:
                    break
                reason = accept(r)
                if reason:
                    rejected.append({"coco_id": r["coco_id"], "reason": reason})
                    continue
                r["seed"] = 2026101800 + len(real)
                real.append(r)
            save("prompt_manifest.partial.json", real)
            save(
                "state.json",
                {
                    "phase": "data_preparation_COCO",
                    "selected": len(real),
                    "target": 2048,
                },
            )
            print("COCO", len(real), "/2048", flush=True)
            if len(real) >= 2048:
                break
    assert len(real) == 2048
    # Recheck all old COCO against the expanded dataset (do not silently reuse overlap).
    ph_old = []
    px_old = set()
    sha_old = {r["sha256"] for r in old}
    for r in old:
        h, px = inspect(r)
        ph_old.append(h)
        px_old.add(px)
    for r in real[:512]:
        h, px = inspect(r)
        assert (
            r["sha256"] not in sha_old
            and px not in px_old
            and not any((h ^ q).bit_count() <= 6 for q in ph_old)
        ), "Retained COCO overlaps expanded pool"
    save("prompt_manifest.json", real)
    save(
        "data_audit.json",
        {
            "old_dataset_rows": 4096,
            "labels": dict(counts),
            "COCO_rows": 2048,
            "protected_rows": len(protected),
            "rejected": rejected,
            "byte_pixel_group_phash_le6_screened": True,
            "semantic_scene_identity_not_guaranteed": True,
        },
    )
    save(
        "original_train_overlap_audit.json",
        {"old_train_vs_protected_pixel_or_phash_le6_collisions": []},
    )
    save(
        "data_ready.json",
        {
            "passed": True,
            "originals": 4096,
            "COCO_real": 2048,
            "all_current_SHA_verified": True,
            "old1024_retained": True,
            "old_COCO512_retained": True,
        },
    )


if __name__ == "__main__":
    main()
