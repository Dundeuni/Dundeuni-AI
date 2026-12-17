"""Immutable learned image head over the official Community Forensics encoder."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from scipy.special import expit
from torchvision import transforms

from .detectors import GenerationDetector


class LearnedGenerationDetector:
    name = "Community Forensics encoder + Dundeuni supervised linear head"

    def __init__(self, device, head_path, expected_sha256, root):
        raw = Path(head_path).read_bytes()
        actual = hashlib.sha256(raw).hexdigest()
        if actual != expected_sha256:
            raise RuntimeError("Learned generation head integrity mismatch")
        saved = json.loads(raw)
        self.mean = np.asarray(saved["mean"], dtype=np.float64)
        self.std = np.asarray(saved["std"], dtype=np.float64)
        self.theta = np.asarray(saved["theta"], dtype=np.float64)
        self.threshold = float(saved["threshold"])
        if (
            self.mean.shape != (384,)
            or self.std.shape != (384,)
            or self.theta.shape != (385,)
            or not all(np.isfinite(v).all() for v in [self.mean, self.std, self.theta])
            or not np.all(self.std > 0)
            or not 0 <= self.threshold <= 1
        ):
            raise RuntimeError("Invalid learned generation head parameters")
        self.encoder_sha256 = (
            "b89f36275f3bf5e2b040eee36597a8f19db051bff9a473a9cf7b2466284fb387"
        )
        expected = {
            "model.safetensors": self.encoder_sha256,
            "config.json": "877416e73aac0fdbc1be723f5ddf674e"
            "78a2350305865ad9031564b287b60147",
        }
        for name, digest in expected.items():
            if (
                hashlib.sha256(
                    (root / "models/community_forensics" / name).read_bytes()
                ).hexdigest()
                != digest
            ):
                raise RuntimeError("Frozen generation encoder integrity mismatch")
        self.base = GenerationDetector(device, root)
        self.device = device
        self.head_sha256 = actual

    def score_features(self, features):
        features = np.asarray(features, dtype=np.float64)
        if features.shape != (384,) or not np.isfinite(features).all():
            raise ValueError("Invalid generation representation")
        logit = float(
            ((features - self.mean) / self.std) @ self.theta[:-1] + self.theta[-1]
        )
        return logit, float(expit(logit))

    @torch.inference_mode()
    def predict(self, image: Image.Image):
        crop = transforms.CenterCrop(384)(self.base.resize(image))
        tensor = self.base.tensorize(crop).unsqueeze(0).to(self.device)
        features = self.base.model.forward_head(
            self.base.model.forward_features(tensor), pre_logits=True
        )
        if features.shape != (1, 384) or not torch.isfinite(features).all():
            raise RuntimeError("Invalid encoder representation")
        logit, score = self.score_features(features[0].float().cpu().numpy())
        return {
            "model": self.name,
            "score": score,
            "raw_logit": logit,
            "decision": "SUSPECTED" if score >= self.threshold else "NO_CLEAR_SIGNAL",
            "threshold": self.threshold,
            "head_sha256": self.head_sha256,
            "encoder_sha256": self.encoder_sha256,
            "preprocessing": "resize-short-440-bilinear/center-crop-384/imagenet-v1",
            "score_semantics": (
                "classifier signal; not a calibrated probability "
                "of image generation or fraud"
            ),
        }
