from __future__ import annotations

import json
from pathlib import Path

import torch
from PIL import Image
from safetensors.torch import load_file
from torchvision import transforms

ROOT = Path(__file__).resolve().parents[1]
MEAN = [0.485, 0.456, 0.406]
STD = [0.229, 0.224, 0.225]


class GenerationDetector:
    name = "Community Forensics ViT-S/16 384"

    def __init__(self, device: str):
        import timm

        self.device = device
        config = json.loads(
            (ROOT / "models/community_forensics/config.json").read_text()
        )
        if (config["model_size"], config["input_size"], config["patch_size"]) != (
            "small",
            384,
            16,
        ):
            raise RuntimeError("Unexpected official model configuration")
        self.model = timm.create_model(
            "vit_small_patch16_384.augreg_in21k_ft_in1k",
            pretrained=False,
            num_classes=1,
        )
        state = load_file(str(ROOT / "models/community_forensics/model.safetensors"))
        # Upstream ViTClassifier wraps timm as self.vit. No architecture changes.
        state = {k.removeprefix("vit."): v for k, v in state.items()}
        self.model.load_state_dict(state, strict=True)
        self.model.eval().to(device)
        self.resize = transforms.Resize(
            440, interpolation=transforms.InterpolationMode.BILINEAR
        )
        self.tensorize = transforms.Compose(
            [transforms.ToTensor(), transforms.Normalize(MEAN, STD)]
        )

    def views(self, image: Image.Image):
        resized = self.resize(image)
        # First view matches the official evaluation center crop exactly.
        center = transforms.CenterCrop(384)(resized)
        w, h = resized.size
        crops = [("center", center)]
        boxes = [(0, 0), (w - 384, 0), (0, h - 384), (w - 384, h - 384)]
        for name, (x, y) in zip(
            ["top_left", "top_right", "bottom_left", "bottom_right"], boxes
        ):
            crops.append((name, resized.crop((x, y, x + 384, y + 384))))
        return crops

    @torch.inference_mode()
    def predict(self, image: Image.Image) -> dict:
        views = self.views(image)
        scores = []
        # Sequential inference bounds activation memory; no mixed precision on Pascal.
        for name, crop in views:
            logit = self.model(self.tensorize(crop).unsqueeze(0).to(self.device))
            if not torch.isfinite(logit).all():
                raise RuntimeError("Non-finite generation output")
            scores.append(
                {
                    "view": name,
                    "score": float(torch.sigmoid(logit).item()),
                    "raw_logit": float(logit.item()),
                }
            )
        return {
            "model": self.name,
            "center_score": scores[0]["score"],
            "views": scores,
            "score_range": [
                min(s["score"] for s in scores),
                max(s["score"] for s in scores),
            ],
            "preprocessing": "resize-short-440-bilinear/five-crops-384/imagenet-v1",
            "aggregation_validated": False,
        }
