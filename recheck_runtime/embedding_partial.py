"""Verified frozen FUSED/MaskCLIP classifier plus a MaskCLIP embedding correction."""

import hashlib
import json
from pathlib import Path

import numpy as np
import torch
from scipy.special import expit

from .combined_partial import CombinedPartialDetector as BaseDetector


class EmbeddingPartialDetector:
    name = "FUSED + MaskCLIP representations + frozen CLS embedding correction"

    def __init__(self, device, head_path, expected_sha256, root):
        raw = Path(head_path).read_bytes()
        if hashlib.sha256(raw).hexdigest() != expected_sha256:
            raise RuntimeError("Embedding head integrity mismatch")
        saved = json.loads(raw)
        self.initialize_head(saved)
        self.head_sha256 = expected_sha256
        base_path = (root / saved["base_head_path"].replace("\\", "/")).resolve()
        if root not in base_path.parents:
            raise RuntimeError("Embedding base head outside project")
        self.original = BaseDetector(device, base_path, saved["base_head_sha256"], root)

    def initialize_head(self, saved):
        if saved.get("head_type") != "embedding_linear_correction":
            raise RuntimeError("Unknown embedding head")
        self.mean = np.asarray(saved["mean"], dtype=np.float64)
        self.std = np.asarray(saved["std"], dtype=np.float64)
        self.theta = np.asarray(saved["theta"], dtype=np.float64)
        self.start, self.end = saved["block_slice"]
        self.threshold = float(saved["winner"]["selection"]["threshold"])
        if (
            type(self.start) is not int
            or type(self.end) is not int
            or not 0 <= self.start < self.end <= 1536
            or self.mean.shape != (1536,)
            or self.std.shape != (1536,)
            or self.theta.shape != (self.end - self.start + 1,)
            or not all(np.isfinite(v).all() for v in (self.mean, self.std, self.theta))
            or not np.all(self.std > 0)
            or not 0 <= self.threshold <= 1
        ):
            raise RuntimeError("Invalid embedding classifier parameters")

    def score_embedding(self, base_logit, embedding):
        vector = np.asarray(embedding, dtype=np.float64)
        if vector.shape != (1536,) or not np.isfinite(vector).all():
            raise ValueError("Invalid MaskCLIP embedding")
        normalized = (vector - self.mean) / self.std
        value = float(
            base_logit
            + normalized[self.start : self.end] @ self.theta[:-1]
            + self.theta[-1]
        )
        if not np.isfinite(value):
            raise RuntimeError("Nonfinite embedding correction")
        return value, float(expit(value))

    def predict(self, image, return_maps=True):
        captured = {}

        def capture(name):
            def hook(module, args, result):
                captured[name] = result.detach()

            return hook

        model = self.original.maskclip.model
        hooks = [
            model.cls_aggregator.register_forward_hook(capture("aggregator")),
            model.clip.visual.register_forward_hook(capture("visual")),
        ]
        try:
            output = self.original.predict(image, return_maps=return_maps)
        finally:
            for hook in hooks:
                hook.remove()
        if set(captured) != {"aggregator", "visual"} or not all(
            v.shape == (1, 768) and torch.isfinite(v).all() for v in captured.values()
        ):
            raise RuntimeError("Missing MaskCLIP embedding")
        vector = (
            torch.cat([captured[k][0] for k in ("aggregator", "visual")]).cpu().numpy()
        )
        value, score = self.score_embedding(output["raw_logit"], vector)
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
