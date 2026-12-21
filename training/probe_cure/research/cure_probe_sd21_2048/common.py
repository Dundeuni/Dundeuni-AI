# Bootstrap local model paths or environment before importing dependencies.
# ruff: noqa: E402
import os

os.environ.update(
    PYTHONDONTWRITEBYTECODE="1",
    OMP_NUM_THREADS="4",
    OPENBLAS_NUM_THREADS="4",
    HF_HUB_OFFLINE="1",
    TRANSFORMERS_OFFLINE="1",
)
import hashlib
import json
import subprocess
import sys
import time
from pathlib import Path

import numpy as np  # noqa: F401
import torch

P = Path(os.environ.get("PROBE_ROOT", Path(__file__).resolve().parents[2])).resolve()
RUN_DIR = P / "runs/20261020_cure_probe_sd21_2048"
D = P / "data/cure_probe_sd21_2048"
W = P / "weights/PROBE_SD21_base"
RUN_DIR.mkdir(parents=True, exist_ok=True)
D.mkdir(parents=True, exist_ok=True)
sys.path.insert(0, str(P / "third_party/CuRe"))
from cure.model import load_model
from cure.preprocess import preprocess_image as preprocess_image


def read(p):
    return json.loads(Path(p).read_text("utf-8-sig"))


def sha(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(4 * 1024**2), b""):
            h.update(b)
    return h.hexdigest()


def save(name, obj):
    p = RUN_DIR / name
    t = p.with_suffix(p.suffix + ".partial")
    t.write_text(
        json.dumps(obj, ensure_ascii=False, indent=2, allow_nan=False), "utf-8"
    )
    for _i in range(30):
        try:
            t.replace(p)
            return
        except PermissionError:
            time.sleep(0.1)
    raise RuntimeError(f"Cannot replace {p}")


def log(name, obj):
    with (RUN_DIR / name).open("a", encoding="utf-8") as f:
        f.write(json.dumps(obj, ensure_ascii=False, allow_nan=False) + "\n")


def local(s):
    path = Path(s)
    if path.is_file():
        return str(path)
    normalized = str(s).replace(chr(92), "/")
    for anchor in ("data/", "runs/", "weights/"):
        if "/" + anchor in normalized:
            return str(P / anchor / normalized.split("/" + anchor, 1)[1])
    return str(P / normalized)


def digest(state):
    h = hashlib.sha256()
    for k, v in sorted(state.items()):
        h.update(k.encode())
        h.update(v.detach().cpu().contiguous().numpy().tobytes())
    return h.hexdigest()


def cure():
    assert torch.cuda.is_available(), "CUDA required; no CPU fallback"
    return load_model(
        checkpoint=P / "third_party/CuRe/weights/cure_adapter.pt",
        base_checkpoint=P / "weights/CuRe/PE-Core-L14-336.pt",
        device="cuda",
    )


def logits(m, x):
    return m.head((m.backbone(x) - m.mu) @ m.W)


def frozen(m):
    return digest(
        {
            k: v
            for k, v in m.state_dict().items()
            if k in ["mu", "W", "head.weight", "head.bias"]
        }
    )


_last = 0


def cool():
    global _last
    if time.monotonic() - _last < 10:
        return
    t = int(
        subprocess.check_output(
            [
                "nvidia-smi",
                "--query-gpu=temperature.gpu",
                "--format=csv,noheader,nounits",
            ],
            text=True,
            timeout=15,
        ).splitlines()[0]
    )
    _last = time.monotonic()
    if t >= 80:
        started = time.monotonic()
        print("cooling own GPU workload", t, flush=True)
        while t > 74:
            time.sleep(3)
            t = int(
                subprocess.check_output(
                    [
                        "nvidia-smi",
                        "--query-gpu=temperature.gpu",
                        "--format=csv,noheader,nounits",
                    ],
                    text=True,
                    timeout=15,
                ).splitlines()[0]
            )
        log("cooling.jsonl", {"seconds": time.monotonic() - started, "temperature": t})


def checkpoint_blocks(m):
    from torch.utils.checkpoint import checkpoint

    for block in m.backbone.transformer.resblocks:
        forward = block.forward

        def run(x, fn=forward):
            return (
                checkpoint(fn, x, use_reentrant=False)
                if torch.is_grad_enabled()
                else fn(x)
            )

        block.forward = run


def eval_rows():
    return [
        r
        for r in read(P / "runs/20261010_probe_cure/evaluation_manifest.json")["rows"]
        if r["condition"] == "original"
    ]
