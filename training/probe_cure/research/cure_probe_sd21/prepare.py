import collections
import concurrent.futures

import requests
from common import D, P, hashlib, local, np, read, save, sha
from PIL import Image
from scipy.fftpack import dct


def phash(im):
    a = np.asarray(
        im.convert("L").resize((32, 32), Image.Resampling.LANCZOS), dtype=float
    )
    a = dct(dct(a, axis=0), axis=1)[:8, :8]
    bits = (a > np.median(a)).flatten()
    return int("".join("1" if b else "0" for b in bits), 2)


def pixel(im):
    return hashlib.sha256(
        np.asarray(im.convert("RGB"), dtype=np.uint8).tobytes()
    ).hexdigest()


def main():
    old = P / "runs/20261010_probe_cure"
    train = [
        r
        for r in read(old / "train_manifest.json")["rows"]
        if r["condition"] == "original"
    ]
    protect = []
    for name in [
        "validation_manifest.json",
        "calibration_manifest.json",
        "evaluation_manifest.json",
    ]:
        protect += [r for r in read(old / name)["rows"] if r["condition"] == "original"]
    forbidden_sha = {r["sha256"] for r in protect}
    forbidden_pixel = {r.get("decoded_rgb8_pixel_sha256") for r in protect}
    forbidden_groups = {r.get("group_id") for r in protect}
    assert not any(
        r["sha256"] in forbidden_sha
        or (r.get("group_id") and r["group_id"] in forbidden_groups)
        for r in train
    )
    hashes = []
    pixels = set(forbidden_pixel)
    allsha = set(forbidden_sha)
    protected_hashes = []
    protected_pixels = set()
    old_collisions = []
    for i, r in enumerate(protect + train):
        p = local(r["path"])
        assert sha(p) == r["sha256"]
        with Image.open(p) as im:
            hh = phash(im)
            px = pixel(im)
            hashes.append(hh)
            pixels.add(px)
        if i < len(protect):
            protected_hashes.append(hh)
            protected_pixels.add(px)
        elif px in protected_pixels or any(
            (hh ^ v).bit_count() <= 6 for v in protected_hashes
        ):
            old_collisions.append(r["key"])
        allsha.add(r["sha256"])
        if (i + 1) % 500 == 0:
            print("audit existing", i + 1, flush=True)
    save(
        "original_train_overlap_audit.json",
        {"old_train_vs_protected_pixel_or_phash_le6_collisions": old_collisions},
    )
    assert not old_collisions, (
        "Historical original training overlaps protected panel; audit before proceeding"
    )
    annotations = read(D / "captions_train2014.json")
    images = {r["id"]: r for r in annotations["images"]}
    seen = set()
    candidates = []
    for a in annotations["annotations"]:
        if a["image_id"] in seen:
            continue
        seen.add(a["image_id"])
        r = images[a["image_id"]]
        candidates.append(
            {
                "coco_id": r["id"],
                "file_name": r["file_name"],
                "caption_id": a["id"],
                "prompt": a["caption"],
                "url": r.get(
                    "coco_url",
                    "http://images.cocodataset.org/train2014/" + r["file_name"],
                ),
            }
        )

    def acquire(r):
        p = D / "real" / r["file_name"]
        p.parent.mkdir(exist_ok=True)
        if not p.exists():
            rr = requests.get(
                "https://s3.amazonaws.com/images.cocodataset.org/train2014/"
                + r["file_name"],
                timeout=60,
            )
            rr.raise_for_status()
            p.write_bytes(rr.content)
        with Image.open(p) as im:
            hh = phash(im)
            pp = pixel(im)
            size = im.size
        return {
            **r,
            "path": str(p),
            "sha256": sha(p),
            "decoded_rgb8_pixel_sha256": pp,
            "phash64": f"{hh:016x}",
            "size": size,
            "label": 0,
        }

    accepted = []
    rejected = []
    idx = 0
    with concurrent.futures.ThreadPoolExecutor(max_workers=6) as ex:
        while len(accepted) < 512:
            batch = candidates[idx : idx + 32]
            idx += 32
            for r in ex.map(acquire, batch):
                hh = int(r["phash64"], 16)
                reason = None
                if r["sha256"] in allsha or r["decoded_rgb8_pixel_sha256"] in pixels:
                    reason = "exact byte/pixel overlap"
                elif any((hh ^ x).bit_count() <= 6 for x in hashes):
                    reason = "pHash Hamming distance <=6"
                if reason:
                    rejected.append({"coco_id": r["coco_id"], "reason": reason})
                    continue
                if len(accepted) >= 512:
                    break
                r["seed"] = 2026101800 + len(accepted)
                accepted.append(r)
                hashes.append(hh)
                pixels.add(r["decoded_rgb8_pixel_sha256"])
                allsha.add(r["sha256"])
            print("COCO accepted", len(accepted), "rejected", len(rejected), flush=True)
    save("prompt_manifest.json", accepted)
    save("original_train_manifest.json", train)
    save(
        "data_audit.json",
        {
            "original_train_images": len(train),
            "original_train_labels": dict(
                collections.Counter(r["label"] for r in train)
            ),
            "protected_rows": len(protect),
            "coco_real_and_prompt_count": len(accepted),
            "rejected": rejected,
            "byte_pixel_and_pHash_distance_le6_screened": True,
            "semantic_scene_identity_not_guaranteed": True,
            "evaluation_manifest_sha256": sha(old / "evaluation_manifest.json"),
            "original_train_manifest_sha256": sha(old / "train_manifest.json"),
        },
    )


if __name__ == "__main__":
    main()
