"""Frozen contextual classifier; FUSED remains the location-map producer."""

import hashlib
import json
import math
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from scipy.special import expit

from .embedding_partial import EmbeddingPartialDetector


class ContextCorrection(torch.nn.Module):
    def __init__(self, width):
        super().__init__()
        self.layers = torch.nn.Sequential(
            torch.nn.Linear(1536, width),
            torch.nn.GELU(),
            torch.nn.Dropout(0.2),
            torch.nn.Linear(width, 1),
        )

    def forward(self, features, offset):
        return offset + self.layers(features)[:, 0]


class ContextPartialDetector:
    name = "FUSED + MaskCLIP frozen CLS and spatial context classifier"

    def __init__(self, device, head_path, expected_sha256, root):
        raw = Path(head_path).read_bytes()
        if hashlib.sha256(raw).hexdigest() != expected_sha256:
            raise RuntimeError("Context head integrity mismatch")
        saved = json.loads(raw)
        self.initialize_head(saved)
        self.head_sha256 = expected_sha256
        base_path = (root / saved["base_head_path"].replace("\\", "/")).resolve()
        if root not in base_path.parents:
            raise RuntimeError("Context base head outside project")
        self.original = EmbeddingPartialDetector(
            device, base_path, saved["base_head_sha256"], root
        )

    def initialize_head(self, saved):
        if (
            saved.get("head_type") != "maskclip_context_residual"
            or saved["winner"]["mode"] != "context_residual"
        ):
            raise RuntimeError("Unknown context classifier")
        self.mean = np.asarray(saved["mean"], dtype=np.float64)
        self.std = np.asarray(saved["std"], dtype=np.float64)
        self.threshold = float(saved["winner"]["selection"]["threshold"])
        width = saved["winner"]["width"]
        if (
            type(width) is not int
            or not 0 < width <= 256
            or self.mean.shape != (1536,)
            or self.std.shape != (1536,)
            or not np.isfinite(self.mean).all()
            or not np.isfinite(self.std).all()
            or not np.all(self.std > 0)
            or not 0 <= self.threshold <= 1
        ):
            raise RuntimeError("Invalid context classifier parameters")
        state = {
            k: torch.tensor(v, dtype=torch.float32) for k, v in saved["state"].items()
        }
        if not all(torch.isfinite(v).all() for v in state.values()):
            raise RuntimeError("Nonfinite context classifier state")
        self.context = ContextCorrection(width)
        self.context.load_state_dict(state, strict=True)
        self.context.eval().requires_grad_(False)

    @staticmethod
    def pooled_features(grid, probability):
        if (
            grid.shape != (1, 256, 32, 32)
            or grid.dtype != torch.float32
            or not torch.isfinite(grid).all()
        ):
            raise RuntimeError("Invalid MaskCLIP spatial representation")
        probability = torch.as_tensor(probability, device=grid.device)
        if probability.shape != (512, 512) or not torch.isfinite(probability).all():
            raise RuntimeError("Invalid MaskCLIP probability map")
        cells = F.adaptive_avg_pool2d(probability[None, None], (32, 32))
        indices = cells.flatten().topk(math.ceil(1024 * 0.01)).indices
        flat = grid.flatten(2)
        pooled = torch.cat(
            [flat.mean(-1), flat.std(-1, correction=0), flat[:, :, indices].mean(-1)],
            dim=1,
        )[0]
        if pooled.shape != (768,) or not torch.isfinite(pooled).all():
            raise RuntimeError("Invalid MaskCLIP pooled features")
        return pooled

    def score_context(self, base_logit, features):
        vector = np.asarray(features, dtype=np.float64)
        if (
            vector.shape != (1536,)
            or not np.isfinite(vector).all()
            or not math.isfinite(base_logit)
        ):
            raise ValueError("Invalid context representation")
        normalized = ((vector - self.mean) / self.std).astype(np.float32)
        offset = torch.tensor([base_logit], dtype=torch.float32)
        if not np.isfinite(normalized).all() or not torch.isfinite(offset).all():
            raise RuntimeError("Context representation outside FP32 range")
        with torch.inference_mode():
            value = float(self.context(torch.from_numpy(normalized)[None], offset)[0])
        if not math.isfinite(value):
            raise RuntimeError("Nonfinite context classifier output")
        return value, float(expit(value))

    def predict(self, image, return_maps=True):
        captured = {}

        def spatial(module, args, output):
            captured["grid"] = F.adaptive_avg_pool2d(args[0], (32, 32)).detach()
            captured["logits"] = output.detach()

        def cls(module, args, output):
            captured["cls"] = output.detach()

        model = self.original.original.maskclip.model
        hooks = [
            model.aggregator.mask_decoder.predict.register_forward_hook(spatial),
            model.cls_aggregator.register_forward_hook(cls),
        ]
        try:
            output = self.original.predict(image, return_maps=return_maps)
        finally:
            for hook in hooks:
                hook.remove()
        if set(captured) != {"grid", "logits", "cls"} or captured["cls"].shape != (
            1,
            768,
        ):
            raise RuntimeError("Missing MaskCLIP context")
        with torch.inference_mode():
            mask = F.interpolate(
                captured["logits"], size=(512, 512), mode="bilinear", align_corners=True
            ).sigmoid()[0, 0]
            pooled = self.pooled_features(captured["grid"], mask)
        vector = np.r_[captured["cls"][0].cpu().numpy(), pooled.cpu().numpy()]
        value, score = self.score_context(output["raw_logit"], vector)
        output["base_head_sha256"] = output["head_sha256"]
        output.update(
            model=self.name,
            raw_logit=value,
            score=score,
            threshold=self.threshold,
            head_sha256=self.head_sha256,
            decision="SUSPECTED" if score >= self.threshold else "NO_CLEAR_SIGNAL",
        )
        return output
