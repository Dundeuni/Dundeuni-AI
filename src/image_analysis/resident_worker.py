"""Private, single-flight RGB protocol for isolated model environments."""

from __future__ import annotations

import argparse
import contextlib
import json
import os
import sys
import tempfile
import time
from collections.abc import Iterator
from pathlib import Path
from typing import Any

from PIL import Image


def stripe_ranges(height: int, width: int) -> Iterator[tuple[int, int, int, int]]:
    # TruFor ph3 has 17 stride-one 3x3 convolutions. Preserve each output
    # pixel’s full receptive field. Only true image boundaries see padding.
    rows = max(1, 360000 // width - 34)
    for start in range(0, height, rows):
        end = min(start + rows, height)
        yield max(0, start - 17), min(height, end + 17), start, end


def bound_noiseprint(model: Any) -> None:
    compute = model.dncnn.forward

    def forward(rgb: Any) -> Any:
        h, w = rgb.shape[-2:]
        if h * w <= 360_000:
            return compute(rgb)
        result = rgb.new_empty((rgb.shape[0], 1, h, w))
        for lo, hi, start, end in stripe_ranges(h, w):
            result[:, :, start:end, :] = compute(rgb[:, :, lo:hi, :].contiguous())[
                :, :, start - lo : end - lo, :
            ]
        return result

    model.dncnn.forward = forward


def bound_attention(layer: Any) -> None:
    # Keep every key/value in each softmax. Split only independent queries.
    original = layer.forward

    def forward(x: Any, H: int, W: int) -> Any:
        b, n, c = x.shape
        heads = layer.num_heads
        d = c // heads
        if n * heads <= 30000:
            return original(x, H, W)
        q = layer.q(x).reshape(b, n, heads, d).transpose(1, 2)
        context = x
        if layer.sr_ratio > 1:
            spatial = x.transpose(1, 2).reshape(b, c, H, W)
            context = layer.norm(layer.sr(spatial).flatten(2).transpose(1, 2))
        k, v = layer.kv(context).reshape(b, -1, 2, heads, d).permute(2, 0, 3, 1, 4)
        y = q.new_empty(q.shape)
        step = 8192 // heads
        for i in range(0, n, step):
            part = q[:, :, i : i + step]
            weights = ((part @ k.transpose(-2, -1)) * layer.scale).softmax(dim=-1)
            y[:, :, i : i + step] = layer.attn_drop(weights) @ v
            del weights
        return layer.proj_drop(layer.proj(y.transpose(1, 2).reshape(b, n, c)))

    layer.forward = forward


def bound_decoder(head: Any) -> None:
    import torch  # type: ignore[import-not-found]

    original = head.forward

    def forward(inputs: Any, return_feats: bool = False) -> Any:
        h, w = inputs[0].shape[-2:]
        if return_feats or h * w <= 30000:
            return original(inputs, return_feats)
        # Preserve the full bilinear grid. The remaining layers are 1x1
        # convolutions and evaluation-mode normalization/dropout.
        levels = []
        for i in (4, 3, 2, 1):
            x = inputs[i - 1]
            y = (
                getattr(head, f"linear_c{i}")(x)
                .transpose(1, 2)
                .reshape(x.shape[0], -1, *x.shape[-2:])
            )
            if i != 1:
                y = torch.nn.functional.interpolate(
                    y, size=(h, w), mode="bilinear", align_corners=head.align_corners
                )
            levels.append(y)
        step = max(1, 8192 // w)
        pieces = []
        for j in range(0, h, step):
            joined = torch.cat([z[:, :, j : j + step] for z in levels], dim=1)
            pieces.append(head.linear_pred(head.dropout(head.linear_fuse(joined))))
            del joined
        return torch.cat(pieces, dim=2)

    head.forward = forward


def bound_trufor(model: Any) -> None:
    bound_noiseprint(model)
    for block in model.backbone.modules():
        if type(block).__name__ == "Attention":
            bound_attention(block)
    bound_decoder(model.decode_head)
    bound_decoder(model.decode_head_conf)


def load(name: str, root: Path, probe: str) -> Any:
    import torch

    torch.set_num_threads(4)
    if name in ("C21", "F203"):
        sys.path.insert(0, str(Path(__file__).parent))
        from recheck_worker import load_detector  # type: ignore[import-not-found]

        detector = load_detector(root, name, "cpu")
        if name == "C21":
            return lambda im, fmt: detector.predict(im)["score"]
        torch.set_num_threads(8)
        if os.getenv("DUNDEUNI_MASKCLIP_CUDA") == "1":
            maskclip = detector.original.original.maskclip
            maskclip.device = torch.device("cuda")
            maskclip.model.to(maskclip.device)
        return lambda im, fmt: detector.predict(im, return_maps=False)["score"]

    if name == "CuRe":
        sys.path.insert(0, str(root / "third_party/CuRe"))
        from cure.model import load_model  # type: ignore[import-not-found]
        from cure.preprocess import preprocess_image  # type: ignore[import-not-found]

        model = load_model(
            checkpoint=root / "third_party/CuRe/weights/cure_adapter.pt",
            base_checkpoint=root / "weights/CuRe/PE-Core-L14-336.pt",
            device="cpu",
        )
        state = torch.load(probe, map_location="cpu", weights_only=True, mmap=True)
        model.load_state_dict(state["state_dict"], strict=True)
        del state
        model = model.cuda().eval()

        def cure(im: Image.Image, fmt: str) -> float:
            # Official preprocessing selects the Q96 step by suffix. Always
            # transport normalized pixels losslessly, even for JPEG inputs.
            with tempfile.TemporaryDirectory() as folder:
                path = Path(folder) / {"PNG": "input.png", "JPEG": "input.jpg"}[fmt]
                im.save(path, format="PNG", compress_level=0)
                tensor = preprocess_image(path)
            with torch.inference_mode():
                logits = model(tensor.unsqueeze(0).cuda())
                if logits.shape != (1, 2) or not bool(torch.isfinite(logits).all()):
                    raise ValueError("Invalid CuRe logits")
                return float(logits.softmax(1)[0, 1].float().cpu())

        return cure

    if name != "TruFor":
        raise ValueError("Unknown worker")
    source = root / "third_party/TruFor/TruFor_train_test"
    sys.path.insert(0, str(source))
    import numpy as np  # type: ignore[import-not-found]
    from lib.config import config, update_config  # type: ignore[import-not-found]
    from lib.utils import get_model  # type: ignore[import-not-found]

    weight = source / "pretrained_models/weights/trufor.pth.tar"
    os.chdir(source)
    update_config(
        config,
        argparse.Namespace(
            experiment="trufor_ph3", opts=["TEST.MODEL_FILE", str(weight)]
        ),
    )
    torch.backends.cudnn.benchmark = config.CUDNN.BENCHMARK
    torch.backends.cudnn.deterministic = config.CUDNN.DETERMINISTIC
    torch.backends.cudnn.enabled = config.CUDNN.ENABLED
    model = get_model(config)
    model.load_state_dict(torch.load(str(weight), map_location="cpu")["state_dict"])
    model = model.cuda().eval()

    if os.getenv("DUNDEUNI_TRUFOR_LOW_MEMORY") == "1":
        bound_trufor(model)

    def trufor(im: Image.Image, fmt: str) -> float:
        rgb = torch.tensor(np.array(im).transpose(2, 0, 1), dtype=torch.float) / 256.0
        with torch.no_grad():
            _, conf, det, _ = model(rgb.unsqueeze(0).cuda(), save_np=False)
            if conf is None or det is None:
                raise ValueError("Missing TruFor output")
            return float(det.sigmoid().item())

    return trufor


def main() -> None:
    name, root, probe = sys.argv[1:]
    output = sys.stdout
    with contextlib.redirect_stdout(sys.stderr):
        predict = load(name, Path(root), probe)
        import torch

        timings = []
        with Image.new("RGB", (512, 512)) as sample:
            for _ in range(3 if name == "F203" else 1):
                start = time.monotonic()
                if not 0 <= float(predict(sample, "PNG")) <= 1:
                    raise ValueError("Invalid warmup")
                timings.append(time.monotonic() - start)
        if name in ("CuRe", "TruFor") or (
            name == "F203" and os.getenv("DUNDEUNI_MASKCLIP_CUDA") == "1"
        ):
            torch.cuda.empty_cache()
        # The initial pass includes kernel initialization, paid at startup.
        warm = max(timings[-2:])
        print(json.dumps([name, warm]), file=output, flush=True)
        stream = sys.stdin.buffer
        while line := stream.readline():
            token, w, h, fmt = json.loads(line)
            value = None
            try:
                with Image.frombytes("RGB", (w, h), stream.read(3 * w * h)) as image:
                    value = float(predict(image, fmt))
                    if not 0 <= value <= 1:
                        value = None
            except Exception:
                value = None
            finally:
                if name == "TruFor" or (
                    name == "F203" and os.getenv("DUNDEUNI_MASKCLIP_CUDA") == "1"
                ):
                    torch.cuda.empty_cache()
            print(json.dumps([token, value], allow_nan=False), file=output, flush=True)


if __name__ == "__main__":
    main()
