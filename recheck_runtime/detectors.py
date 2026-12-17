from __future__ import annotations

import json
from pathlib import Path

from safetensors.torch import load_file
from torchvision import transforms

MEAN = [0.485, 0.456, 0.406]
STD = [0.229, 0.224, 0.225]


class GenerationDetector:
    name = "Community Forensics ViT-S/16 384"

    def __init__(self, device: str, root: Path):
        import timm

        self.device = device
        config = json.loads(
            (root / "models/community_forensics/config.json").read_text()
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
        state = load_file(str(root / "models/community_forensics/model.safetensors"))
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
