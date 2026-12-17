"""Offline adapter for the pinned official 512px MaskCLIP checkpoint."""

import os
import sys
import types
from argparse import Namespace
from pathlib import Path
from unittest.mock import patch

import cv2
import numpy as np
import torch

from .fused_detector import file_hash

CHECKPOINT_SHA256 = "481c8bd16077f942efec2901f93c1bc7008f6992402a1ab69fda2652408ca90f"
MEAN = np.array([0.48145466, 0.4578275, 0.40821073], dtype=np.float32)
STD = np.array([0.26862954, 0.26130258, 0.27577711], dtype=np.float32)


class MaskClipDetector:
    def __init__(self, device, root):
        self.device = torch.device(device)
        dependencies = root / "vendor/extra"
        for path in reversed(
            [dependencies, root / "vendor/openai_clip", root / "vendor/opensdi"]
        ):
            if path == dependencies and not path.is_dir():
                continue
            if not path.is_dir():
                raise RuntimeError(f"MaskCLIP dependency missing: {path}")
            sys.path.insert(0, str(path))
        import clip
        from clip.model import build_model

        registry = Path(
            os.getenv("FORENSICS_MASKCLIP_REGISTRY", str(root / "vendor/IMDLBenCo"))
        )
        if not registry.is_dir():
            raise RuntimeError("MaskCLIP IMDL registry missing")
        if "IMDLBenCo" not in sys.modules:
            namespace = types.ModuleType("IMDLBenCo")
            namespace.__path__ = [str(registry)]
            sys.modules["IMDLBenCo"] = namespace
        from model.MaskCLIP import MaskCLIP, main_keys

        checkpoint = root / "models/maskclip/MaskCLIP_sd15_20241109_08_53_19.pth"
        if file_hash(checkpoint) != CHECKPOINT_SHA256:
            raise RuntimeError("MaskCLIP checkpoint integrity mismatch")
        with torch.serialization.safe_globals([Namespace]):
            payload = torch.load(
                checkpoint, map_location="cpu", weights_only=True, mmap=True
            )
        if vars(payload["args"])["image_size"] != 512:
            raise RuntimeError("MaskCLIP resolution mismatch")
        state = payload["model"]
        clip_state = {
            k.removeprefix("clip."): v
            for k, v in state.items()
            if k.startswith("clip.")
        }
        real_load = torch.load

        def skip_initialization(path, *args, **kwargs):
            if str(path) == "weights/mae_pretrain_vit_base.pth":
                return {"model": {}}
            return real_load(path, *args, **kwargs)

        settings = {**main_keys["ViTL"], "resolution": 512}
        # The checkpoint replaces all CLIP and MAE parameters.
        with (
            patch.dict(main_keys, {"ViTL": settings}),
            patch.object(torch, "load", skip_initialization),
            patch.object(clip, "load", lambda _: (build_model(clip_state), None)),
        ):
            model = MaskCLIP("ViTL")
        model.load_state_dict(state, strict=True)
        self.model = model.eval().requires_grad_(False).to(self.device)
        self.provenance = {
            "checkpoint_sha256": CHECKPOINT_SHA256,
            "source_revision": "02c93d4891303637cb5d6852d3de63a099d69843",
            "input_side": 512,
            "precision": "FP32; no implicit fallback",
        }

    @torch.inference_mode()
    def predict(self, image):
        side = 512
        rgb = cv2.resize(
            np.asarray(image), (side, side), interpolation=cv2.INTER_LINEAR
        )
        x = (
            torch.from_numpy((rgb.astype(np.float32) / 255 - MEAN) / STD)
            .permute(2, 0, 1)[None]
            .to(self.device)
        )
        target = torch.zeros((1, 1, side, side), device=self.device)
        captured = []
        hook = self.model.ce_criterion.register_forward_pre_hook(
            lambda _, args: captured.append(args[0])
        )
        try:
            output = self.model(
                x, target, torch.zeros(1, device=self.device, dtype=torch.long), target
            )
        finally:
            hook.remove()
        (logits,) = captured
        score = logits.softmax(1)[0, 1]
        mask = output["pred_mask"][0, 0]
        if (
            not torch.isfinite(score)
            or not torch.isfinite(mask).all()
            or mask.shape != (side, side)
        ):
            raise RuntimeError("Invalid MaskCLIP output")
        if int(logits.argmax(1)[0]) != int(output["pred_label"][0]):
            raise RuntimeError("MaskCLIP class mismatch")
        return float(score), mask.cpu().numpy()
