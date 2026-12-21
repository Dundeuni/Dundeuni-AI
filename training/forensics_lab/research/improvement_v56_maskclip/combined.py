"""Frozen FUSED+MaskCLIP candidate and native-cache parity check."""

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import numpy as np
import torch
from forensics.fused_detector import FusedDetector
from scipy.special import expit
from smoke import HERE, file_hash, load_model, predict

RESEARCH = HERE.parent
FIT = RESEARCH / "improvement_v53_paired_linear"
HEAD = FIT / "maskclip_frozen.json"
DATA = RESEARCH / "improvement_v45_targeted_data"


class CombinedPartialDetector:
    def __init__(self, head_path=HEAD, adapted=False):
        self.head_sha256 = file_hash(head_path)
        fitted = json.loads(head_path.read_bytes())
        head = fitted["winner"] if adapted else fitted["models"]["paired"]
        self.mean = np.asarray(fitted["mean"], dtype=np.float64)
        self.std = np.asarray(fitted["std"], dtype=np.float64)
        self.theta = np.asarray(
            fitted["theta"] if "residual_state" in fitted else head["theta"],
            dtype=np.float64,
        )
        self.residual = None
        if "residual_state" in fitted:
            self.residual = torch.nn.Sequential(
                torch.nn.Linear(1030, 32), torch.nn.GELU(), torch.nn.Linear(32, 1)
            )
            self.residual.load_state_dict(
                {
                    k: torch.tensor(v, dtype=torch.float32)
                    for k, v in fitted["residual_state"].items()
                },
                strict=True,
            )
            self.residual.eval().requires_grad_(False)
        self.threshold = head["selection"]["threshold"]
        assert self.mean.shape == self.std.shape == (1030,) and self.theta.shape == (
            1031,
        )
        assert (
            np.isfinite(self.theta).all()
            and np.isfinite(self.mean).all()
            and np.all(self.std > 0)
        )
        self.base = FusedDetector("cuda")
        self.maskclip = load_model()

    def score_features(self, vector):
        normalized = (vector - self.mean) / self.std
        value = float(normalized @ self.theta[:-1] + self.theta[-1])
        if self.residual is not None:
            with torch.inference_mode():
                correction = self.residual(
                    torch.from_numpy(normalized.astype(np.float32))[None]
                )[0, 0]
            value += float(correction)
        return value, float(expit(value))

    def predict(self, image, return_maps=True):
        fused = self.base.predict(image, return_maps=return_maps, return_features=True)
        probability, mask = predict(self.maskclip, image, 512)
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
        value, score = self.score_features(np.r_[base.astype(np.float64), extra])
        output = {
            "score": score,
            "raw_logit": value,
            "threshold": self.threshold,
            "decision": "SUSPECTED" if score >= self.threshold else "NO_CLEAR_SIGNAL",
            "head_sha256": self.head_sha256,
        }
        if return_maps:
            maps = {key: fused[key]["map"] for key in ("opensdi", "sofake")}
            output["map"] = (maps["opensdi"] + maps["sofake"]) / 2
            output["maps"] = {**maps, "maskclip": mask}
        return output
