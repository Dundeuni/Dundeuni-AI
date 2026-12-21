# Bootstrap local model paths or environment before importing dependencies.
# ruff: noqa: E402
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
HERE = Path(__file__).resolve().parent
import os

BASE = Path(os.environ.get("FORENSICS_DATA_ROOT", ROOT / "inputs")).resolve()
SEED = "20261103-performance-v1"


def read(p):
    return json.loads(Path(p).read_text(encoding="utf-8"))


def digest(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def resolve(raw):
    p = Path(raw)
    if p.is_file():
        return p
    text = str(raw).replace("\\", "/")
    for anchor in ["/data/", "/runs/"]:
        if anchor in text:
            p = BASE / (anchor[1:] + text.split(anchor, 1)[1])
            if p.is_file():
                return p
    raise FileNotFoundError(raw)


def canonical_group(ds, group):
    text = str(group)
    if ds in {"CocoGlide", "BR-Gen"}:
        value = text.split(":")[-1]
        try:
            return "coco:" + str(int(value))
        except ValueError:
            return "coco:" + value
    if ds == "OpenSDID":
        return "open:" + text.split(":")[-1]
    if ds == "So-Fake-OOD-v3":
        return "so:" + text.split(":")[-1]
    if ds == "AutoSplice":
        return "autosplice:" + text.split(":")[-1]
    return ds.lower() + ":" + text
