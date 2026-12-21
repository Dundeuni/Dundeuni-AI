"""Train matched FUSED heads and evaluate at a validation-selected operating point."""

import hashlib
import json

import numpy as np
import torch
from sklearn.metrics import roc_auc_score
from torchvision import transforms

SEED = 20261115
TGIF_SHA = "fb320ab4dc508927893d15bf4bc95a0211d7eed60ddde9d5d6137a3256ae2011"
TRANSFORM = transforms.Compose(
    [
        transforms.Resize((512, 512)),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
    ]
)


def sha(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(8 * 1024**2), b""):
            digest.update(block)
    return digest.hexdigest()


def read(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def write(path, value):
    temp = path.with_suffix(path.suffix + ".tmp")
    temp.write_text(json.dumps(value, ensure_ascii=False, indent=2), encoding="utf-8")
    temp.replace(path)


def save_tensor_bundle(path, value):
    temp = path.with_suffix(".tmp")
    with temp.open("wb") as stream:
        torch.save(value, stream)
    temp.replace(path)


def metrics(records, cutoff):
    y = np.array([r["label"] for r in records], dtype=bool)
    score = np.array([r["score"] for r in records])
    p = score >= cutoff
    tp, fp, fn, tn = [int(v.sum()) for v in (y & p, ~y & p, y & ~p, ~y & ~p)]
    return dict(
        n=len(records),
        scenes=len({r["group"] for r in records}),
        tp=tp,
        fp=fp,
        fn=fn,
        tn=tn,
        fpr=fp / (fp + tn) if fp + tn else None,
        fnr=fn / (tp + fn) if tp + fn else None,
        image_f1=2 * tp / max(1, 2 * tp + fp + fn) if tp + fn else None,
        auroc=float(roc_auc_score(y, score)) if y.any() and not y.all() else None,
    )
