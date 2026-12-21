# Bootstrap local model paths or environment before importing dependencies.
# ruff: noqa: E402
"""Load official MaskCLIP from a verified self-contained checkpoint."""

import sys
import types
from argparse import Namespace
from pathlib import Path
from unittest.mock import patch

import cv2
import numpy as np
import torch

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path[:0] = [
    str(HERE / "deps"),
    str(ROOT / "vendor/openai_clip"),
    str(ROOT / "vendor/opensdi"),
    str(ROOT),
]
import os
from importlib.util import find_spec

from forensics.fused_detector import file_hash as file_hash
from forensics.imaging import prepare_image as prepare_image

WEIGHT = ROOT / "models/maskclip/MaskCLIP_sd15_20241109_08_53_19.pth"
SHA = "481c8bd16077f942efec2901f93c1bc7008f6992402a1ab69fda2652408ca90f"
MEAN = np.array([0.48145466, 0.4578275, 0.40821073], dtype=np.float32)
STD = np.array([0.26862954, 0.26130258, 0.27577711], dtype=np.float32)


def load_model():
    import clip
    from clip.model import build_model

    namespace = types.ModuleType("IMDLBenCo")
    package = os.getenv("IMDLBENCO_DIR")
    if not package:
        spec = find_spec("IMDLBenCo")
        if not spec or not spec.submodule_search_locations:
            raise ImportError(
                "Install IMDLBenCo or set IMDLBENCO_DIR to its package directory"
            )
        package = next(iter(spec.submodule_search_locations))
    namespace.__path__ = [package]
    sys.modules["IMDLBenCo"] = namespace
    from model.MaskCLIP import MaskCLIP, main_keys

    assert file_hash(WEIGHT) == SHA
    with torch.serialization.safe_globals([Namespace]):
        payload = torch.load(WEIGHT, map_location="cpu", weights_only=True, mmap=True)
    state = payload["model"]
    clip_state = {
        k.removeprefix("clip."): v for k, v in state.items() if k.startswith("clip.")
    }
    assert vars(payload["args"])["image_size"] == 512
    settings = {**main_keys["ViTL"], "resolution": 512}
    real_load = torch.load

    def skip_mae(path, *args, **kwargs):
        if str(path) == "weights/mae_pretrain_vit_base.pth":
            return {"model": {}}
        return real_load(path, *args, **kwargs)

    with (
        patch.dict(main_keys, {"ViTL": settings}),
        patch.object(torch, "load", skip_mae),
        patch.object(clip, "load", lambda _: (build_model(clip_state), None)),
    ):
        model = MaskCLIP("ViTL")
    model.load_state_dict(state, strict=True)
    return model.eval().requires_grad_(False).cuda()


@torch.inference_mode()
def predict(model, image, side):
    rgb = cv2.resize(np.asarray(image), (side, side), interpolation=cv2.INTER_LINEAR)
    x = (
        torch.from_numpy((rgb.astype(np.float32) / 255 - MEAN) / STD)
        .permute(2, 0, 1)[None]
        .cuda()
    )
    target = torch.zeros((1, 1, side, side), device="cuda")
    captured = []
    hook = model.ce_criterion.register_forward_pre_hook(
        lambda _, args: captured.append(args[0])
    )
    try:
        output = model(
            x, target, torch.zeros(1, device="cuda", dtype=torch.long), target
        )
    finally:
        hook.remove()
    (logits,) = captured
    score = logits.softmax(1)[0, 1]
    mask = output["pred_mask"][0, 0]
    assert (
        torch.isfinite(score)
        and torch.isfinite(mask).all()
        and mask.shape == (side, side)
    )
    assert int(logits.argmax(1)[0]) == int(output["pred_label"][0])
    return float(score), mask.cpu().numpy()
