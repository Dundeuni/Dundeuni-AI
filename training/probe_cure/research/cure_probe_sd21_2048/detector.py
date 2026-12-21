import argparse
import random

from common import (
    RUN_DIR,
    D,
    P,
    Path,
    checkpoint_blocks,
    cool,
    cure,
    digest,
    frozen,
    local,
    log,
    logits,
    preprocess_image,
    read,
    save,
    sha,
    time,
    torch,
)
from PIL import Image
from prepare import phash, pixel
from torch.nn import functional as F


def trainable(m, arm):
    m.requires_grad_(False)
    for n, p in m.named_parameters():
        if n.startswith("backbone.") and (
            arm == "encoder"
            or any(t in n for t in ["lora_A_q", "lora_B_q", "lora_A_v", "lora_B_v"])
        ):
            p.requires_grad_(True)
    return [p for p in m.parameters() if p.requires_grad]


def dump(path, obj):
    path = Path(path)
    tmp = path.with_suffix(".partial.pt")
    torch.save(obj, tmp)
    tmp.replace(path)


def preflight():
    torch.set_num_threads(4)
    torch.manual_seed(20261018)
    m = cure()
    checkpoint_blocks(m)
    fixed = frozen(m)
    params = trainable(m, "encoder")
    m.train()
    torch.cuda.reset_peak_memory_stats()
    r = (
        read(RUN_DIR / "prompt_manifest.json")[0]
        if (RUN_DIR / "prompt_manifest.json").exists()
        else next(
            r
            for r in read(P / "runs/20261010_probe_cure/train_manifest.json")["rows"]
            if r["condition"] == "original" and r["label"] == 0
        )
    )
    x = preprocess_image(local(r["path"])).unsqueeze(0).cuda()
    opt = torch.optim.AdamW(params, lr=1e-6, weight_decay=1e-6, foreach=False)
    loss = F.cross_entropy(
        logits(m, x), torch.zeros(1, dtype=torch.long, device="cuda")
    )
    loss.backward()
    assert torch.isfinite(loss) and all(
        p.grad is None or torch.isfinite(p.grad).all() for p in params
    )
    torch.nn.utils.clip_grad_norm_(params, 1.0)
    opt.step()
    assert frozen(m) == fixed
    save(
        "encoder_preflight.json",
        {
            "passed": True,
            "diagnostic_optimizer_steps": 1,
            "actual_training_steps": 0,
            "checkpoint_saved": False,
            "input": r["path"],
            "loss": float(loss.detach()),
            "trainable_parameters": sum(p.numel() for p in params),
            "peak_GiB": torch.cuda.max_memory_allocated() / 2**30,
            "projection_mu_and_head_unchanged": True,
            "full_encoder_and_existing_LoRA": True,
        },
    )
    print(
        "full encoder optimizer preflight passed",
        torch.cuda.max_memory_allocated() / 2**30,
        flush=True,
    )


def audit_generated():
    assert read(RUN_DIR / "generator_complete.json")["generated"] == 2048
    protected = []
    for name in [
        "validation_manifest.json",
        "calibration_manifest.json",
        "evaluation_manifest.json",
    ]:
        protected += [
            r
            for r in read(P / "runs/20261010_probe_cure" / name)["rows"]
            if r["condition"] == "original"
        ]
    hh = []
    pp = set()
    ss = set()
    for r in protected:
        with Image.open(local(r["path"])) as im:
            hh.append(phash(im))
            pp.add(pixel(im))
        ss.add(r["sha256"])
    generated = []
    collisions = []
    for i, r in enumerate(read(RUN_DIR / "prompt_manifest.json")):
        p = (
            (P / "data/cure_probe_sd21_512/generated" / f"{i:04d}.png")
            if i < 512
            else (D / "generated" / f"{i:04d}.png")
        )
        with Image.open(p) as im:
            h = phash(im)
            px = pixel(im)
        sh = sha(p)
        if sh in ss or px in pp or any((h ^ other).bit_count() <= 6 for other in hh):
            collisions.append(i)
        generated.append(
            {
                "path": str(p),
                "label": 1,
                "sha256": sh,
                "decoded_rgb8_pixel_sha256": px,
                "phash64": f"{h:016x}",
                "coco_id": r["coco_id"],
                "seed": r["seed"],
                "source_prompt_caption_id": r["caption_id"],
            }
        )
    save(
        "generated_audit.json",
        {
            "protected_rows": len(protected),
            "images": len(generated),
            "collisions_indices": collisions,
            "pHash_hamming_cutoff": 6,
            "semantic_independence_not_guaranteed": True,
        },
    )
    assert not collisions, "Generated/protected overlap requires review before training"
    save("generated_manifest.json", generated)


def training_rows():
    old = read(RUN_DIR / "original_train_manifest.json")
    real = read(RUN_DIR / "prompt_manifest.json")
    fake = read(RUN_DIR / "generated_manifest.json")
    rng = random.Random(20261018)
    pools = [
        [r for r in old if r["label"] == 0],
        [r for r in old if r["label"] == 1],
        real,
        fake,
    ]
    assert all(len(p) == 2048 for p in pools)
    for p in pools:
        rng.shuffle(p)
    batches = []
    for j in range(512):
        batches.append([r for p in pools for r in p[4 * j : 4 * j + 4]])
    return batches


def train(arm):
    torch.set_num_threads(4)
    torch.manual_seed(20261018)
    assert read(RUN_DIR / "encoder_preflight.json")["passed"]
    if (RUN_DIR / f"{arm}_training_complete.json").exists():
        return
    batches = training_rows()
    m = cure()
    checkpoint_blocks(m)
    fixed = frozen(m)
    base_digest = digest(m.backbone.state_dict())
    params = trainable(m, arm)
    m.train()
    opt = torch.optim.AdamW(params, lr=1e-6, weight_decay=1e-6, foreach=False)
    checkpoint_file = RUN_DIR / f"{arm}_resume.pt"
    start = 0
    names = {n for n, p in m.named_parameters() if p.requires_grad}
    save(
        f"{arm}_trainable_parameters.json",
        {"count": sum(p.numel() for p in params), "names": sorted(names)},
    )
    before_lora = digest({n: p for n, p in m.named_parameters() if n in names})
    if checkpoint_file.exists():
        c = torch.load(checkpoint_file, map_location="cpu", weights_only=True)
        m.load_state_dict(c["model"])
        opt.load_state_dict(c["optimizer"])
        start = c["completed_updates"]
        del c
    started = time.monotonic()
    torch.cuda.reset_peak_memory_stats()
    preprocess_seconds = 0
    # One epoch visits each unique file once. Do not retain ~11GB of unused CPU tensors.
    for j in range(start, 512):
        cool()
        opt.zero_grad(set_to_none=True)
        lossvalue = 0
        for r in batches[j]:
            key = r["path"]
            t = time.monotonic()
            path = local(key)
            assert sha(path) == r["sha256"]
            x = preprocess_image(path).unsqueeze(0).cuda()
            preprocess_seconds += time.monotonic() - t
            loss = (
                F.cross_entropy(logits(m, x), torch.tensor([r["label"]], device="cuda"))
                / 16
            )
            assert torch.isfinite(loss)
            loss.backward()
            lossvalue += float(loss.detach())
        assert all(p.grad is None or torch.isfinite(p.grad).all() for p in params)
        norm = torch.nn.utils.clip_grad_norm_(params, 1.0)
        opt.step()
        log(
            f"{arm}_training.jsonl",
            {
                "update": j + 1,
                "loss": lossvalue,
                "gradient_norm": float(norm),
                "seconds_this_process": time.monotonic() - started,
            },
        )
        save(
            "state.json",
            {
                "phase": arm + "_training",
                "updates": j + 1,
                "total": 512,
                "seconds_this_process": time.monotonic() - started,
            },
        )
        print(arm, "update", j + 1, "/512", round(lossvalue, 5), flush=True)
        if (j + 1) % 16 == 0:
            assert frozen(m) == fixed
            dump(
                checkpoint_file,
                {
                    "model": m.state_dict(),
                    "optimizer": opt.state_dict(),
                    "completed_updates": j + 1,
                },
            )
    assert frozen(m) == fixed
    if arm == "lora":
        reference = cure().cpu()
        assert digest(
            {n: p for n, p in m.backbone.named_parameters() if "lora_" not in n}
        ) == digest(
            {n: p for n, p in reference.backbone.named_parameters() if "lora_" not in n}
        )
        del reference
    changed = before_lora != digest(
        {n: p for n, p in m.named_parameters() if n in names}
    )
    assert changed
    final = RUN_DIR / f"{arm}_detector.pt"
    dump(
        final,
        {
            "state_dict": {k: v.detach().cpu() for k, v in m.state_dict().items()},
            "arm": arm,
            "protocol_sha256": sha(RUN_DIR / "protocol.json"),
        },
    )
    save(
        f"{arm}_training_complete.json",
        {
            "passed": True,
            "updates": 512,
            "effective_batch": 16,
            "micro_batch": 1,
            "original_examples": 4096,
            "probe_examples": 4096,
            "generated_images": 2048,
            "projection_mu_and_head_bitwise_unchanged": True,
            "frozen_digest": fixed,
            "encoder_before_digest": base_digest,
            "encoder_after_digest": digest(m.backbone.state_dict()),
            "trainable_parameters": sum(p.numel() for p in params),
            "seconds_this_process": time.monotonic() - started,
            "preprocess_seconds": preprocess_seconds,
            "peak_GiB": torch.cuda.max_memory_allocated() / 2**30,
            "checkpoint_sha256": sha(final),
            "updated_parameters_changed": changed,
        },
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("mode", choices=("preflight", "audit", "train"))
    mode = parser.parse_args().mode
    if mode == "preflight":
        preflight()
    elif mode == "audit":
        audit_generated()
    else:
        train("encoder")
