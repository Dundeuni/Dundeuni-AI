"""Frozen TGIF FUSED features and two trainable image classifiers."""

import sys
from unittest.mock import patch

import torch
from torch import nn
from torch.nn import functional as F

STAGES = ("third1", "third2", "third3", "third", "last1", "last")
CHANNELS = (320, 320, 320, 320, 512, 512)
GRID = 16


def load_core(source, checkpoint, backbone, device):
    import timm

    sys.path.insert(0, str(source))
    from eval.opensdi import build_model

    create_model = timm.create_model

    def create_local(name, *args, **kwargs):
        if name == "convnext_xxlarge.clip_laion2b_soup":
            kwargs["pretrained_cfg_overlay"] = {
                "file": str(backbone),
                "hf_hub_id": None,
            }
        return create_model(name, *args, **kwargs)

    with patch.object(timm, "create_model", create_local):
        return build_model(str(checkpoint), device).requires_grad_(False).eval()


def frozen_features(core, image):
    stages, pooled, weighted = [], [], []

    def capture_stages(module, args, output):
        stages.extend(output[key] for key in STAGES)

    def capture_image(module, args):
        pooled.append(args[0])

    def capture_weighted(module, args, output):
        weighted.append(output.permute(0, 3, 1, 2))

    hooks = [
        core.encoder.register_forward_hook(capture_stages),
        core.head.register_forward_pre_hook(capture_image),
        core.lmu.norm.register_forward_hook(capture_weighted),
    ]
    try:
        output = core(image)
    finally:
        for hook in hooks:
            hook.remove()
    if len(stages) != len(STAGES) or len(pooled) != 1 or len(weighted) != 1:
        raise RuntimeError("Unexpected FUSED feature layout")
    return dict(
        stages=tuple(stages),
        pooled=pooled[0],
        weighted=weighted[0],
        original=output["cls_logits"].float().softmax(dim=1)[:, 1],
    )


class ImageHead(nn.Module):
    def __init__(self, fusion):
        super().__init__()
        self.fusion = fusion
        width = 32
        self.classifier = nn.Sequential(
            nn.LayerNorm(514), nn.Linear(514, 64), nn.GELU(), nn.Linear(64, 1)
        )
        self.project_weighted = nn.Sequential(
            nn.Conv2d(512, width, 1), nn.GroupNorm(4, width)
        )
        self.local = nn.Sequential(
            nn.Conv2d(width, width, 3, padding=1), nn.GELU(), nn.Conv2d(width, 1, 1)
        )
        if fusion == "progressive":
            self.project = nn.ModuleList(
                nn.Sequential(nn.Conv2d(channels, width, 1), nn.GroupNorm(4, width))
                for channels in CHANNELS
            )
            self.refine = nn.ModuleList(
                nn.Sequential(
                    nn.Conv2d(width, width, 3, padding=1, groups=width),
                    nn.Conv2d(width, width, 1),
                    nn.GroupNorm(4, width),
                    nn.GELU(),
                )
                for _ in CHANNELS
            )
            del self.project_weighted

    def forward(self, features, return_map=False):
        pooled = features["pooled"].float()
        if self.fusion == "global":
            summary = pooled.new_zeros((len(pooled), 2))
        else:
            if self.fusion == "weighted":
                spatial = self.project_weighted(features["weighted"].float())
            else:
                spatial = None
                for stage, project, refine in reversed(
                    list(zip(features["stages"], self.project, self.refine))
                ):
                    lateral = project(stage.float())
                    if spatial is not None:
                        spatial = F.interpolate(
                            spatial,
                            size=lateral.shape[-2:],
                            mode="bilinear",
                            align_corners=False,
                        )
                        lateral = lateral + spatial
                    spatial = refine(lateral)
            spatial_logits = self.local(spatial)
            local = spatial_logits.flatten(1)
            top_mean = local.topk(max(1, local.shape[1] // 16), dim=1).values.mean(
                dim=1
            )
            summary = torch.stack((local.mean(dim=1), top_mean), dim=1)
        logits = self.classifier(torch.cat((pooled, summary), dim=1)).squeeze(1)
        return (logits, spatial_logits) if return_map else logits
