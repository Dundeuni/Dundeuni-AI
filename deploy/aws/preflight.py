"""Validate image assets without starting inference."""

import json
import os
import sys
from pathlib import Path

from image_analysis.cure import CureAdapter, digest
from image_analysis.fused_inference import WEIGHTS
from image_analysis.recheck import VERSIONS, Cascade
from image_analysis.recheck_worker import BUNDLED, MANIFEST_SHA256, verify
from image_analysis.service import utc_now
from image_analysis.stride_adapter import HEAD_SHA, TGIF_SHA
from image_analysis.trufor import TruForAdapter


def check(probe, tgif):
    base = Path(os.environ["DUNDEUNI_CURE_ROOT"])
    lab = Path(os.environ["DUNDEUNI_RECHECK_ASSETS"])
    policy = Cascade.configured(utc_now)
    if not policy or set(policy.profiles) != {"IMAGE", "SCREEN_CROP"}:
        raise ValueError("Missing QA policy or hash mismatch")
    print(CureAdapter(base, probe_checkpoint=probe).model_version)
    tru = TruForAdapter(base)
    if not tru.matches_recheck(VERSIONS["TruFor"]):
        raise ValueError("Unexpected TruFor release")
    print(tru.model_version)
    for path, expected in [
        (tgif, TGIF_SHA),
        (base / "training-weighted-mask.pt", HEAD_SHA),
        *((base / "weights/FUSED" / k, v) for k, v in WEIGHTS.items()),
    ]:
        if digest(path) != expected:
            raise ValueError(f"Unexpected weight: {path.name}")
    manifest = BUNDLED / "sha256.json"
    verify(manifest, MANIFEST_SHA256)
    for name, expected in json.loads(manifest.read_bytes()).items():
        verify(BUNDLED / name, expected)
    for spec in json.loads((BUNDLED / "models.json").read_bytes()).values():
        verify(lab / spec["head_path"], spec["head_sha256"])
    print("STRIDE/FUSED, C21 and F203 heads, QA policy OK")


if __name__ == "__main__":
    check(Path(sys.argv[1]), Path(sys.argv[2]))
