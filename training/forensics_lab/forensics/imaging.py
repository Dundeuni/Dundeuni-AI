from __future__ import annotations

import hashlib
import io
import math
import warnings
from dataclasses import dataclass

import numpy as np
from PIL import Image, ImageOps, UnidentifiedImageError

MAX_BYTES = 12 * 1024 * 1024
MAX_PIXELS = 20_000_000
Image.MAX_IMAGE_PIXELS = MAX_PIXELS


class InputError(ValueError):
    pass


@dataclass
class PreparedImage:
    image: Image.Image
    metadata: dict
    warnings: list[str]


def prepare_image(data: bytes, roi: list[int] | None = None) -> PreparedImage:
    if not data or len(data) > MAX_BYTES:
        raise InputError("12 MiB 이하의 이미지 파일을 선택해 주세요.")
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("error", Image.DecompressionBombWarning)
            with Image.open(io.BytesIO(data)) as source:
                if source.format not in {"JPEG", "PNG", "WEBP"}:
                    raise InputError("JPEG, PNG, WebP 파일을 지원합니다.")
                if getattr(source, "n_frames", 1) != 1:
                    raise InputError("움직이는 이미지는 지원하지 않습니다.")
                if source.width * source.height > MAX_PIXELS:
                    raise InputError("이미지는 2천만 화소 이하여야 합니다.")
                source.load()
                oriented = ImageOps.exif_transpose(source)
                rgba = oriented.convert("RGBA")
                image = Image.new("RGB", rgba.size, "white")
                image.paste(rgba, mask=rgba.getchannel("A"))
    except InputError:
        raise
    except (
        UnidentifiedImageError,
        OSError,
        ValueError,
        Image.DecompressionBombError,
        Image.DecompressionBombWarning,
    ) as exc:
        raise InputError(
            "이미지를 읽을 수 없습니다. 파일 형식과 크기를 확인해 주세요."
        ) from exc
    original_size = list(image.size)
    if roi is not None:
        if (
            len(roi) != 4
            or any(type(x) is not int for x in roi)
            or not (
                0 <= roi[0] < roi[2] <= image.width
                and 0 <= roi[1] < roi[3] <= image.height
            )
        ):
            raise InputError("선택 영역 좌표가 이미지 범위를 벗어났습니다.")
        image = image.crop(tuple(roi))
    if min(image.size) < 64:
        raise InputError("분석할 영역의 가로와 세로는 각각 64픽셀 이상이어야 합니다.")
    notices = []
    if min(image.size) < 256:
        notices.append("LOW_RESOLUTION")
    if max(image.size) / min(image.size) > 2:
        notices.append("EXTREME_ASPECT_RATIO")
    # Deterministic decoded-pixel identity; independent of metadata and file encoding.
    pixel_hash = hashlib.sha256(
        f"RGB:{image.width}:{image.height}:".encode() + image.tobytes()
    ).hexdigest()
    return PreparedImage(
        image,
        {
            "file_sha256": hashlib.sha256(data).hexdigest(),
            "pixel_sha256": pixel_hash,
            "original_size": original_size,
            "analysis_size": list(image.size),
            "roi": roi,
            "normalization_version": "exif-rgb-white-v1",
        },
        notices,
    )


def map_statistics(probability_map: np.ndarray) -> dict:
    if (
        probability_map.ndim != 2
        or probability_map.size == 0
        or not np.isfinite(probability_map).all()
        or probability_map.min() < 0
        or probability_map.max() > 1
    ):
        raise ValueError("Invalid manipulation map")
    pixels = probability_map.ravel()
    k = max(1, math.ceil(pixels.size * 0.01))
    top = np.partition(pixels, pixels.size - k)[-k:]
    return {
        "top_one_percent_mean": round(float(top.mean()), 6),
        "mean": round(float(pixels.mean()), 6),
        "area_fraction_above_0_5": round(float((pixels >= 0.5).mean()), 6),
        "pixel_threshold": 0.5,
    }


def make_overlay(image: Image.Image, probability_map: np.ndarray) -> tuple[str, str]:
    import base64

    preview = image.copy()
    preview.thumbnail((1024, 1024), Image.Resampling.LANCZOS)
    gray = Image.fromarray(np.uint8(np.clip(probability_map, 0, 1) * 255))
    resized_map = gray.resize(preview.size, Image.Resampling.BILINEAR)
    values = np.asarray(resized_map).astype(np.float32) / 255
    rgb = np.asarray(preview).astype(np.float32)
    alpha = (0.55 * values)[..., None]
    blended = (rgb * (1 - alpha) + np.array([235, 70, 55]) * alpha).astype(np.uint8)
    out = io.BytesIO()
    Image.fromarray(blended).save(out, format="PNG")
    mask = io.BytesIO()
    gray.save(mask, format="PNG")
    return (
        base64.b64encode(out.getvalue()).decode(),
        base64.b64encode(mask.getvalue()).decode(),
    )
