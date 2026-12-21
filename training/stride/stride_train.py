"""Audit the TGIF export and train the STRIDE comparison arms."""

import argparse
import copy
import random
import re
from collections import Counter, defaultdict
from pathlib import Path, PurePosixPath

import numpy as np
import torch
from experiment import (
    SEED,
    TGIF_SHA,
    TRANSFORM,
    metrics,
    read,
    save_tensor_bundle,
    sha,
    write,
)
from model import ImageHead, frozen_features, load_core
from PIL import Image
from torch.nn import functional as F

SPLITS = {"training": 30829, "validation": 4433, "testing": 4459}
LABELS = ("tgif_partial_real", "sd2_partial_fake", "firefly_partial_fake")


def audit(volume, data, out):
    groups = {}
    splits = {}
    for split, expected in SPLITS.items():
        raw = read(volume / f"{split}.json")
        if len(raw) != expected:
            raise ValueError(f"{split}: expected {expected} rows, got {len(raw)}")
        rows = []
        for image, mask, kind in raw:
            relative = PurePosixPath(image).relative_to("/tmp")
            scene = re.match(r"\d+", relative.name).group()
            label = int(kind != LABELS[0])
            if (
                groups.setdefault(scene, split) != split
                or kind not in LABELS
                or bool(mask) != bool(label)
            ):
                raise ValueError(f"Invalid split or label for {image}")
            mask_path = str(PurePosixPath(mask).relative_to("/tmp")) if mask else None
            with Image.open(data / relative) as photo:
                if mask_path:
                    with Image.open(data / mask_path) as target:
                        if (
                            target.size != photo.size
                            or not target.convert("L").getbbox()
                        ):
                            raise ValueError(f"Invalid mask for {image}")
            rows.append(
                dict(
                    image=str(relative),
                    mask=mask_path,
                    scene=scene,
                    kind=kind,
                    label=label,
                )
            )
        if len({r["image"] for r in rows}) != len(rows):
            raise ValueError(f"Duplicate image path in {split}")
        splits[split] = rows
        print(
            split,
            len(rows),
            len({r["scene"] for r in rows}),
            dict(Counter(r["kind"] for r in rows)),
            flush=True,
        )

    def sample(rows, count, rng):
        by_scene = defaultdict(list)
        for row in rows:
            by_scene[row["scene"]].append(row)
        keys = sorted(by_scene)
        rng.shuffle(keys)
        for bucket in by_scene.values():
            rng.shuffle(bucket)
        interleaved = [
            by_scene[k][i]
            for i in range(max(map(len, by_scene.values())))
            for k in keys
            if i < len(by_scene[k])
        ]
        if len(interleaved) < count:
            raise ValueError("Insufficient images in class")
        return interleaved[:count]

    rng = random.Random(SEED)
    training = [[r for r in splits["training"] if r["kind"] == kind] for kind in LABELS]
    smoke = [r for rows in training for r in sample(rows, 32, rng)]
    pilot = [
        r
        for rows, count in zip(training, (1558, 4221, 4221))
        for r in sample(rows, count, rng)
    ]
    write(out / "manifest.json", dict(smoke=smoke, pilot=pilot, **splits))
    print("Audit complete. Smoke: 96 images. Pilot: 10,000 images.", flush=True)


class TrainHead(ImageHead):
    def __init__(self, fusion, original_lmu):
        super().__init__(fusion)
        if fusion == "weighted":
            self.lmu = copy.deepcopy(original_lmu).cpu().requires_grad_(False)
            for index in range(1, 7):
                getattr(self.lmu, f"gamma{index}").requires_grad_(True)

    def forward(self, features, return_map=True):
        if self.fusion == "weighted":
            features = dict(
                features,
                weighted=self.lmu.fuse_features(
                    [s.float() for s in features["stages"]]
                ),
            )
        return super().forward(features, return_map=return_map)


def bundle(data, row, core, device):
    with Image.open(data / row["image"]) as image:
        x = TRANSFORM(image.convert("RGB")).unsqueeze(0).to(device)
    if row["mask"]:
        with Image.open(data / row["mask"]) as source:
            gray = source.convert("L").resize((512, 512), Image.Resampling.NEAREST)
            mask = torch.from_numpy(
                np.array(gray) > (0 if gray.getextrema()[1] <= 1 else 127)
            )
            if not mask.any():
                raise ValueError(f"Mask disappeared after resizing: {row['mask']}")
    else:
        mask = torch.zeros((512, 512), dtype=torch.bool)
    with torch.no_grad(), torch.autocast("cuda", dtype=torch.float16):
        features = frozen_features(core, x)
    tensors = [features["pooled"], *features["stages"]]
    if not all(torch.isfinite(t).all() for t in tensors):
        raise ValueError(f"Nonfinite features: {row['image']}")
    return dict(
        pooled=features["pooled"][0].half().cpu(),
        stages=tuple(s[0].half().cpu() for s in features["stages"]),
        mask=mask,
    )


def run(args):
    device = torch.device("cuda")
    manifest = read(args.out / "manifest.json")
    rows = manifest[args.split]
    validation = manifest["validation"] if args.split != "smoke" else []
    checkpoint = args.volume / "opensdi-20epoch/latest.pth"
    backbone = args.volume / "convnext.safetensors"
    if sha(checkpoint) != TGIF_SHA:
        raise ValueError("Unexpected TGIF checkpoint hash")
    cache = args.cache or args.out / f"features-{args.split}"
    cache.mkdir(parents=True, exist_ok=True)
    provenance = dict(
        manifest=sha(args.out / "manifest.json"),
        checkpoint=TGIF_SHA,
        backbone_bytes=backbone.stat().st_size,
        backbone_path=str(backbone),
        feature_code=sha(Path(__file__).with_name("model.py")),
        bundle_code=sha(Path(__file__)),
        torch=torch.__version__,
    )
    cache_metadata = cache / "provenance.json"
    if cache_metadata.exists():
        if read(cache_metadata) != provenance:
            raise ValueError("Cache provenance differs")
    else:
        write(cache_metadata, provenance)
    lmu_path = cache / "lmu.pt"
    paths = [cache / f"{i:06d}.pt" for i in range(len(rows) + len(validation))]
    if not lmu_path.exists() or any(not p.exists() for p in paths):
        core = load_core(args.source, checkpoint, backbone, device)
        if core.training or any(p.requires_grad for p in core.parameters()):
            raise ValueError("FUSED is not frozen")
        save_tensor_bundle(lmu_path, core.lmu.state_dict())
        for i, (row, path) in enumerate(zip(rows + validation, paths), 1):
            if not path.exists():
                save_tensor_bundle(path, bundle(args.data, row, core, device))
            if i % 32 == 0 or i == len(paths):
                print(f"Features {i}/{len(paths)}", flush=True)
        del core
        torch.cuda.empty_cache()
    else:
        import sys

        sys.path.insert(0, str(args.source))
    if args.prepare_only:
        return
    from fused.model.decoder import MultiScaleFusion

    lmu = MultiScaleFusion()
    lmu.load_state_dict(torch.load(lmu_path, weights_only=True, map_location="cpu"))

    def batch(indices):
        items = [
            torch.load(paths[i], weights_only=True, map_location="cpu") for i in indices
        ]
        f = dict(
            pooled=torch.stack([v["pooled"] for v in items]).to(device),
            stages=tuple(
                torch.stack(s).to(device) for s in zip(*(v["stages"] for v in items))
            ),
        )
        target = torch.stack([v["mask"] for v in items]).to(device).float().unsqueeze(1)
        examples = rows + validation
        y = torch.tensor([examples[i]["label"] for i in indices], device=device).float()
        return f, target, y

    for arm in args.arms:
        fusion, labels = arm.split("-")
        torch.manual_seed(SEED)
        head = TrainHead(fusion, lmu).to(device)
        optimizer = torch.optim.AdamW(
            [p for p in head.parameters() if p.requires_grad], lr=1e-4
        )
        state_path = args.out / f"{args.split}-{arm}.pt"
        record_path = args.out / f"{args.split}-{arm}.json"
        initial = {key: p.detach().clone() for key, p in head.named_parameters()}
        checked_resume = False
        history = []
        for epoch in range(1, args.epochs + 1):
            head.train()
            order = list(range(len(rows)))
            random.Random(SEED + epoch).shuffle(order)
            losses = []
            for start in range(0, len(order), args.batch):
                f, target, y = batch(order[start : start + args.batch])
                logits, edit = head(f)
                loss = F.binary_cross_entropy_with_logits(logits, y)
                if labels == "mask":
                    edit = F.interpolate(
                        edit,
                        size=target.shape[-2:],
                        mode="bilinear",
                        align_corners=False,
                    )
                    p = edit.sigmoid().flatten(1)
                    g = target.flatten(1)
                    dice = (
                        1
                        - ((2 * (p * g).sum(1) + 1) / (p.sum(1) + g.sum(1) + 1)).mean()
                    )
                    loss = (
                        loss + F.binary_cross_entropy_with_logits(edit, target) + dice
                    )
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                if not torch.isfinite(loss) or any(
                    p.grad is None or not torch.isfinite(p.grad).all()
                    for p in head.parameters()
                    if p.requires_grad
                ):
                    raise ValueError(f"{arm}: missing or nonfinite learning signal")
                optimizer.step()
                losses.append(float(loss.detach()))
                if (
                    args.split == "smoke"
                    and not checked_resume
                    and start >= len(order) // 2
                ):
                    save_tensor_bundle(
                        state_path,
                        dict(
                            model=head.state_dict(),
                            optimizer=optimizer.state_dict(),
                            step=start,
                        ),
                    )
                    saved = torch.load(
                        state_path, weights_only=True, map_location=device
                    )
                    restored = TrainHead(fusion, lmu).to(device)
                    restored.load_state_dict(saved["model"])
                    resumed = torch.optim.AdamW(
                        [p for p in restored.parameters() if p.requires_grad], lr=1e-4
                    )
                    resumed.load_state_dict(saved["optimizer"])
                    head, optimizer = restored, resumed
                    checked_resume = True
            result = dict(
                epoch=epoch, updates=len(losses), mean_loss=sum(losses) / len(losses)
            )
            if validation:
                from sklearn.metrics import roc_curve

                head.eval()
                scores, pixel = [], []
                with torch.no_grad():
                    for i in range(len(rows), len(paths), args.batch):
                        f, target, y = batch(range(i, min(i + args.batch, len(paths))))
                        logits, edit = head(f)
                        scores.extend(
                            dict(label=int(label), score=score, group=row["scene"])
                            for label, score, row in zip(
                                y.tolist(),
                                logits.sigmoid().tolist(),
                                validation[i - len(rows) :],
                            )
                        )
                        pred = (
                            F.interpolate(
                                edit,
                                size=target.shape[-2:],
                                mode="bilinear",
                                align_corners=False,
                            )
                            >= 0
                        )
                        truth = target.bool()
                        tp = (pred & truth).flatten(1).sum(1)
                        union = (pred | truth).flatten(1).sum(1)
                        denom = pred.flatten(1).sum(1) + truth.flatten(1).sum(1)
                        pixel.extend(
                            zip(
                                (2 * tp[y.bool()] / denom[y.bool()]).tolist(),
                                (tp[y.bool()] / union[y.bool()]).tolist(),
                            )
                        )
                fpr, tpr, cuts = roc_curve(
                    [v["label"] for v in scores],
                    [v["score"] for v in scores],
                    drop_intermediate=False,
                )
                idx = max(
                    np.flatnonzero(fpr <= 0.20),
                    key=lambda j: (tpr[j], -fpr[j], cuts[j]),
                )
                result.update(
                    validation=metrics(scores, float(cuts[idx])),
                    threshold=float(cuts[idx]) if np.isfinite(cuts[idx]) else "inf",
                    pixel_f1=float(np.mean([x[0] for x in pixel])),
                    iou=float(np.mean([x[1] for x in pixel])),
                )
            history.append(result)
            save_tensor_bundle(
                state_path,
                dict(
                    model=head.state_dict(),
                    optimizer=optimizer.state_dict(),
                    epoch=epoch,
                ),
            )
            if validation:
                save_tensor_bundle(
                    state_path.with_stem(f"{state_path.stem}-epoch{epoch:02d}"),
                    dict(model=head.state_dict(), epoch=epoch, validation=result),
                )
                write(record_path, dict(images=len(rows), history=history))
            print(arm, result, flush=True)
        changed = [
            key
            for key, p in head.named_parameters()
            if not torch.equal(p, initial[key])
        ]
        groups = (
            "lmu.gamma" if fusion == "weighted" else "refine.",
            "local.",
            "classifier.",
        )
        if not all(any(key.startswith(group) for key in changed) for group in groups):
            raise ValueError(f"{arm}: intended module did not update")
        if any(
            not p.requires_grad and key in changed for key, p in head.named_parameters()
        ):
            raise ValueError(f"{arm}: frozen weight changed")
        if args.split == "smoke" and not checked_resume:
            raise ValueError("Smoke run did not exercise checkpoint resume")
        write(
            record_path,
            dict(
                images=len(rows),
                history=history,
                resumed=checked_resume,
                updated=changed,
                git_or_checkpoint=TGIF_SHA,
                peak_reserved_mib=torch.cuda.max_memory_reserved() / 2**20,
            ),
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("audit", "train"))
    for name in ("volume", "data", "out"):
        parser.add_argument(f"--{name}", required=True, type=Path)
    parser.add_argument("--source", type=Path)
    parser.add_argument("--cache", type=Path)
    parser.add_argument("--prepare-only", action="store_true")
    parser.add_argument(
        "--split", choices=("smoke", "pilot", "training"), default="smoke"
    )
    parser.add_argument("--epochs", type=int, default=1)
    parser.add_argument("--batch", type=int, default=8)
    parser.add_argument(
        "--arms",
        nargs="+",
        choices=(
            "weighted-mask",
            "progressive-mask",
            "weighted-image",
            "progressive-image",
        ),
        default=("weighted-mask",),
    )
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(4)
    if args.action == "audit":
        audit(args.volume, args.data, args.out)
    else:
        if not args.source or args.batch < 1 or args.epochs < 1:
            parser.error(
                "Training requires --source and positive batch and epoch counts"
            )
        run(args)
