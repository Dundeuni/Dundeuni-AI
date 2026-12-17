"""Frozen FUSED + MaskCLIP classifier; location output remains a separate producer."""

import hashlib
import json
from pathlib import Path

import numpy as np
import torch
from scipy.special import expit

from .fused_detector import FusedDetector
from .maskclip_detector import MaskClipDetector


class CombinedPartialDetector:
    name = "FUSED + MaskCLIP frozen representations + residual classifier"

    def __init__(self, device, head_path, expected_sha256, root):
        raw = Path(head_path).read_bytes()
        if hashlib.sha256(raw).hexdigest() != expected_sha256:
            raise RuntimeError("Combined partial head integrity mismatch")
        self.initialize_head(json.loads(raw))
        self.head_sha256 = expected_sha256
        self.base = FusedDetector(device, root)
        self.maskclip = MaskClipDetector(device, root)

    def initialize_head(self, saved):
        self.mean = np.asarray(saved["mean"], dtype=np.float64)
        self.std = np.asarray(saved["std"], dtype=np.float64)
        self.theta = np.asarray(saved["theta"], dtype=np.float64)
        self.threshold = float(saved["winner"]["selection"]["threshold"])
        if (
            self.mean.shape != (1030,)
            or self.std.shape != (1030,)
            or self.theta.shape != (1031,)
            or not all(np.isfinite(v).all() for v in (self.mean, self.std, self.theta))
            or not np.all(self.std > 0)
            or not 0 <= self.threshold <= 1
        ):
            raise RuntimeError("Invalid combined partial head")
        self.residual = torch.nn.Sequential(
            torch.nn.Linear(1030, 32), torch.nn.GELU(), torch.nn.Linear(32, 1)
        )
        state = {
            k: torch.tensor(v, dtype=torch.float32)
            for k, v in saved["residual_state"].items()
        }
        if not all(torch.isfinite(v).all() for v in state.values()):
            raise RuntimeError("Nonfinite residual head")
        self.residual.load_state_dict(state, strict=True)
        self.residual.eval().requires_grad_(False)

    def score_features(self, features):
        vector = np.asarray(features, dtype=np.float64)
        if vector.shape != (1030,) or not np.isfinite(vector).all():
            raise ValueError("Invalid combined partial representation")
        normalized = (vector - self.mean) / self.std
        value = float(normalized @ self.theta[:-1] + self.theta[-1])
        with torch.inference_mode():
            value += float(
                self.residual(torch.from_numpy(normalized.astype(np.float32))[None])[
                    0, 0
                ]
            )
        if not np.isfinite(value):
            raise RuntimeError("Nonfinite combined classifier output")
        return value, float(expit(value))

    def predict(self, image, return_maps=True):
        fused = self.base.predict(image, return_maps=return_maps, return_features=True)
        probability, mask = self.maskclip.predict(image)
        p = np.clip(probability, 1e-8, 1 - 1e-8)
        flat = mask.ravel()
        n = len(flat) // 100
        extra = [
            float(np.log(p / (1 - p))),
            float(flat.mean()),
            float(np.partition(flat, -n)[-n:].mean()),
            float((flat >= 0.5).mean()),
        ]
        base = np.r_[
            fused["opensdi"]["features"],
            fused["sofake"]["features"],
            fused["opensdi"]["logit_margin"],
            fused["sofake"]["logit_margin"],
        ].astype(np.float32)
        logit, score = self.score_features(np.r_[base.astype(np.float64), extra])
        result = {
            "model": self.name,
            "score": score,
            "raw_logit": logit,
            "threshold": self.threshold,
            "decision": "SUSPECTED" if score >= self.threshold else "NO_CLEAR_SIGNAL",
            "head_sha256": self.head_sha256,
            "maskclip_provenance": self.maskclip.provenance,
            "score_semantics": (
                "classifier signal; not a calibrated probability "
                "of manipulation or fraud"
            ),
            "preprocessing": (
                "FUSED resize512x512/ImageNet; "
                "MaskCLIP OpenCV-linear512x512/CLIP normalization"
            ),
            "map_producer": (
                "equal arithmetic mean of FUSED checkpoint maps, "
                "threshold0.5; separate from image head"
            ),
        }
        if return_maps:
            maps = {key: fused[key]["map"] for key in ("opensdi", "sofake")}
            result["map"] = (maps["opensdi"] + maps["sofake"]) / 2
            result["maps"] = {**maps, "maskclip": mask}
        return result
