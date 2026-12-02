"""Resolve portable asset locations and validate the frozen inference policy."""
from dataclasses import dataclass
import json
import math
import os
from pathlib import Path


PACKAGE_ROOT = Path(__file__).resolve().parents[2]


@dataclass(frozen=True)
class Settings:
    root: Path
    base_dir: Path
    device: str
    policy: dict

    @classmethod
    def from_env(cls):
        root = Path(os.environ.get("AI_TEXT_PACKAGE_ROOT", PACKAGE_ROOT)).resolve()
        policy = json.loads((root / "config/serving.json").read_text(encoding="utf-8"))
        validate_policy(policy)
        configured = Path(os.environ.get("AI_TEXT_BASE_DIR", "runtime/ax-base"))
        base = configured if configured.is_absolute() else root / configured
        device = os.environ.get("AI_TEXT_DEVICE", "auto")
        if device not in ("auto", "cpu", "cuda_bf16"):
            raise ValueError("AI_TEXT_DEVICE must be auto, cpu or cuda_bf16")
        return cls(root, base.resolve(), device, policy)


def validate_policy(policy):
    # This release reproduces one already-frozen policy, not a threshold tuner.
    expected = {
        "short_limit": 384, "input_limit": 768, "overlap": 96,
        "aggregation": "coverage_margin_mean", "warning_margin_boundary": -4.15625,
        "threshold_comparison": "strict_greater_than", "max_text_chars": 4000,
    }
    if any(policy.get(key) != value for key, value in expected.items()):
        raise ValueError("The frozen A.X31 policy was changed; revalidation is required")
    if not math.isfinite(policy["warning_margin_boundary"]):
        raise ValueError("Invalid warning boundary")
    if not 1 <= policy.get("max_windows", 0) <= 32:
        raise ValueError("Invalid window limit")
    if not 1 <= policy.get("cpu_threads", 0) <= 16:
        raise ValueError("Invalid CPU thread count")
