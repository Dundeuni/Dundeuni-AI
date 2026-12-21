"""Research adapter for the official FUSED checkpoints. No score policy inside."""

from __future__ import annotations

import hashlib
import inspect
import os
import sys
from pathlib import Path
from unittest.mock import patch

import torch
from PIL import Image
from torchvision import transforms

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_SOURCE = ROOT / "inputs"


def file_hash(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(8 * 1024**2), b""):
            digest.update(block)
    return digest.hexdigest()


class FusedDetector:
    name = "FUSED / AI partial-edit detection"

    def __init__(self, device="cpu", checkpoints=("opensdi", "sofake")):
        import timm
        import yaml

        source = Path(os.getenv("FORENSICS_FUSED_SOURCE", str(DEFAULT_SOURCE)))
        repo = ROOT / "vendor/fused"
        if not repo.exists():
            raise RuntimeError("Pinned FUSED source not installed")
        weights = source / "weights/FUSED"
        self.device = device
        self.models = {}
        self.provenance = {}
        torch.set_num_threads(4)
        sys.path.insert(0, str(repo))
        from fused.checkpoint import load_fused
        from fused.model.model import FUSED

        expected = {
            "opensdi": "7e527d49080a773641cf96915b4b3fa12d571c5b87f35c527f13ab82f148364c",  # noqa: E501
            "sofake": "0f9273ba9d48b1a6de0d2b602c7a26cdd3624967f465ff0683668ef9c4359ad3",  # noqa: E501
            "backbone": "d571d992c3fc1d9d6f771ad4eb0ae4cb63745d3bd0cf3363ecde5ff249e2f155",  # noqa: E501
        }
        backbone = weights / "open_clip_pytorch_model.bin"
        assert file_hash(backbone) == expected["backbone"], (
            "Backbone integrity mismatch"
        )
        real_create = timm.create_model
        semantic = None

        def local_create(name, *args, **kwargs):
            nonlocal semantic
            if name == "convnext_xxlarge.clip_laion2b_soup":
                if semantic is not None:
                    return semantic
                kwargs["pretrained_cfg_overlay"] = {
                    "file": str(backbone),
                    "hf_hub_id": None,
                }
                semantic = real_create(name, *args, **kwargs)
                return semantic
            return real_create(name, *args, **kwargs)

        for kind in checkpoints:
            checkpoint = weights / f"fused_{kind}.pth"
            assert file_hash(checkpoint) == expected[kind], (
                "Task checkpoint integrity mismatch"
            )
            cfg = yaml.safe_load(
                (repo / "configs/model/fused.yaml").read_text(encoding="utf-8")
            )
            cfg.pop("_target_", None)
            raw = torch.load(checkpoint, map_location="cpu", weights_only=False)
            saved = raw.get("cfg", {}).get("model")
            if saved is not None:
                from omegaconf import OmegaConf

                saved = OmegaConf.to_container(OmegaConf.create(saved), resolve=True)
                accepted = set(inspect.signature(FUSED.__init__).parameters)
                cfg.update({k: v for k, v in saved.items() if k in accepted})
            del raw
            with patch.object(timm, "create_model", local_create):
                model = load_fused(
                    FUSED(**cfg), checkpoint, torch.device(device)
                ).eval()
            self.models[kind] = model
            self.provenance[kind] = {
                "checkpoint": str(checkpoint),
                "sha256": expected[kind],
            }
        self.provenance["backbone"] = {
            "path": str(backbone),
            "sha256": expected["backbone"],
        }
        self.provenance["source_revision"] = "e8580ebad33decf0787a96133af4fafee640e024"
        self.provenance["precision"] = "FP32; no implicit fallback"
        reference = next(iter(self.models.values()))
        for model in self.models.values():
            assert model.convnext is reference.convnext
            for name in ("clip_mean", "clip_std", "in_mean", "in_std"):
                assert torch.equal(getattr(model, name), getattr(reference, name)), name
        self.provenance["shared_backbone"] = (
            "exact same frozen module and normaliza"
            "tion buffers; features reused per input"
        )
        self.transform = transforms.Compose(
            [
                transforms.Resize((512, 512)),
                transforms.ToTensor(),
                transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
            ]
        )

    @torch.inference_mode()
    def predict(self, image: Image.Image, return_maps=True, return_features=False):
        x = self.transform(image).unsqueeze(0).to(self.device)
        outputs = {}
        features = None
        # Both official checkpoints use the same frozen backbone and input statistics.
        # Cache that exact feature tensor once per image; heads stay separate.
        for kind, model in self.models.items():
            if features is None:
                converted = (
                    x * (model.in_std / model.clip_std)
                    + (model.in_mean - model.clip_mean) / model.clip_std
                )
                features = model.convnext.forward_features(converted)
            captured = []
            handle = (
                model.head.register_forward_pre_hook(
                    lambda module, inputs, captured=captured: captured.append(
                        inputs[0].detach()
                    )
                )
                if return_features
                else None
            )
            try:
                with patch.object(
                    model.convnext, "forward_features", return_value=features
                ):
                    result = model(x)
            finally:
                if handle is not None:
                    handle.remove()
            logits = result["cls_logits"].float()
            if not torch.isfinite(logits).all():
                raise RuntimeError("Non-finite FUSED class output")
            score = float(logits.softmax(dim=1)[0, 1].item())
            outputs[kind] = {"score": score}
            if return_features:
                if (
                    len(captured) != 1
                    or captured[0].shape != (1, 512)
                    or not torch.isfinite(captured[0]).all()
                ):
                    raise RuntimeError("Unexpected FUSED pooled features")
                outputs[kind]["features"] = captured[0][0].float().cpu().numpy()
                outputs[kind]["logit_margin"] = float(
                    (logits[0, 1] - logits[0, 0]).item()
                )
            if return_maps:
                probability = result["logits"].float().sigmoid()[0, 0]
                if not torch.isfinite(probability).all():
                    raise RuntimeError("Non-finite FUSED map")
                outputs[kind]["map"] = probability.cpu().numpy()
        return outputs
