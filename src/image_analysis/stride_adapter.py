"""STRIDE weighted head over the six FUSED TGIF forensic stages."""

import asyncio
import logging
from pathlib import Path

import torch
from PIL import Image
from torch.nn import functional as F

from image_analysis.adapters import ManipulationOutput
from image_analysis.cure import digest
from image_analysis.fused_adapter import CudaMapAdapter
from image_analysis.fused_inference import Checkpoint, FrozenBackbone

TGIF_SHA = "fb320ab4dc508927893d15bf4bc95a0211d7eed60ddde9d5d6137a3256ae2011"
HEAD_SHA = "a3f991f22cf607a6f8008d38f6615cba3f0952edb6f32753d85c66416a76754c"


class StrideAdapter(CudaMapAdapter):
    model_name = "STRIDE"

    def __init__(self, directory: Path, tgif: Path, head: Path) -> None:
        if not torch.cuda.is_available():
            raise ValueError("STRIDE requires CUDA")
        if digest(tgif) != TGIF_SHA or digest(head) != HEAD_SHA:
            raise ValueError("Unexpected STRIDE checkpoint")
        torch.set_num_threads(4)
        self.backbone = FrozenBackbone(
            directory / "open_clip_pytorch_model.bin", "cuda"
        )
        self.core = Checkpoint(
            torch.load(tgif, map_location="cuda", weights_only=True)["state_dict"]
        )
        self.head = Checkpoint(
            torch.load(head, map_location="cuda", weights_only=True)["model"]
        )
        self.model_version = f"STRIDE-weighted-{HEAD_SHA[:12]}-{TGIF_SHA[:12]}-v1"
        self.parked = False
        self.ready = True

    def gpu_bytes(self) -> int:
        return int(torch.cuda.get_device_properties(0).total_memory)

    def park_backbone(self) -> None:
        # Keep weights in RAM until the next primary, without reopening files.
        # The final ConvNeXt stage accounts for about 1 GB. Keep earlier
        # stages on the GPU to avoid transferring the entire 3.37 GB twice.
        self.backbone.backbone.stages[-1].cpu()
        self.parked = True
        torch.cuda.empty_cache()

    def release_cache(self) -> None:
        torch.cuda.empty_cache()

    async def recover(self) -> bool:
        # CudaMapAdapter.infer drains the prediction thread on cancellation.
        # Never reuse a CUDA context that cannot synchronize or run a fresh pass.
        self.ready = False
        try:
            await asyncio.to_thread(torch.cuda.synchronize)
            self.release_cache()
            with Image.new("RGB", (512, 512)) as sample:
                result = await self.infer(sample)
                result.map.close()
            await asyncio.to_thread(torch.cuda.synchronize)
            self.release_cache()
        except Exception as exc:
            logging.getLogger(__name__).error(
                "STRIDE recovery failed type=%s", type(exc).__name__
            )
            return False
        self.ready = True
        return True

    async def warmup(self) -> None:
        # STRIDE reads semantic features from FrozenBackbone. The TGIF file
        # also contains a full unused convnext.* copy (not convnext_proj).
        self.core.w = {
            key: value
            for key, value in self.core.w.items()
            if not key.startswith("convnext.")
        }
        # Release load-time CUDA buffers before starting the other GPU workers.
        torch.cuda.empty_cache()
        with Image.new("RGB", (512, 512)) as sample:
            result = await self.infer(sample)
            result.map.close()
        torch.cuda.empty_cache()

    @torch.inference_mode()
    def _predict(self, image: Image.Image) -> ManipulationOutput:
        if self.parked:
            self.backbone.backbone.stages[-1].to(self.backbone.device)
            self.parked = False
        with torch.autocast("cuda", dtype=torch.float16):
            x, semantic = self.backbone.inputs(image, self.core.w)
            stages = self.core.stage_features(x)
            forensic = self.core.fuse_stages(stages)
            stream, _ = self.core.joint_stream(forensic, semantic)
            pooled = self.core.pool(stream, "final_attn_pool")[:, 0]
        # The trained head consumes half-precision cached features in float32.
        spatial = self.head.fuse_stages([s.half().float() for s in stages])
        spatial = self.head.conv(spatial, "project_weighted.0")
        w = self.head.w
        spatial = F.group_norm(
            spatial, 4, w["project_weighted.1.weight"], w["project_weighted.1.bias"]
        )
        local = self.head.conv(F.gelu(self.head.conv(spatial, "local.0")), "local.2")
        flat = local.flatten(1)
        top = flat.topk(max(1, flat.shape[1] // 16), dim=1).values.mean(dim=1)
        summary = torch.stack((flat.mean(dim=1), top), dim=1)
        features = torch.cat((pooled.half().float(), summary), dim=1)
        features = self.head.norm(features, "classifier.0")
        hidden = F.gelu(self.head.linear(features, "classifier.1"))
        logit = self.head.linear(hidden, "classifier.3")
        if not torch.isfinite(logit).all() or not torch.isfinite(local).all():
            raise ValueError("Non-finite STRIDE output")
        with Image.fromarray(local[0, 0].sigmoid().cpu().numpy()) as grid:
            localization = grid.resize(image.size, Image.Resampling.BILINEAR)
        return ManipulationOutput(
            score=logit.sigmoid().item(),
            map=localization,
            conf=None,
            imgsize=(image.height, image.width),
        )
