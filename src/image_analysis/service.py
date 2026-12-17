from __future__ import annotations

import asyncio
import json
import logging
import os
import time
from collections.abc import Callable
from datetime import datetime, timezone
from typing import Literal

from PIL import Image

from image_analysis.adapters import GenerationOutput, ManipulationOutput, ModelAdapter
from image_analysis.config import Settings
from image_analysis.cure import CureAdapter
from image_analysis.errors import ModelFailure, TransportError, error_info
from image_analysis.images import NormalizedImage
from image_analysis.overall import make_overall_result
from image_analysis.policy import make_success
from image_analysis.recheck import Cascade, LocalScorer
from image_analysis.resident import Resident
from image_analysis.schemas import Envelope, ModelKind, ModelResult


def utc_now() -> datetime:
    return datetime.now(timezone.utc)


def timestamp(value: datetime) -> str:
    return value.isoformat(timespec="milliseconds").replace("+00:00", "Z")


class AnalysisService:
    def __init__(
        self,
        settings: Settings,
        adapters: dict[ModelKind, ModelAdapter],
        clock: Callable[[], datetime] = utc_now,
    ) -> None:
        self.settings = settings
        self.adapters = adapters
        self.clock = clock
        self.cascade = (
            Cascade.configured(clock)
            if settings.mode == "CURE_STRIDE" and settings.probe_cure
            else None
        )
        # A failed cleanup quarantines future requests, as well as this envelope.
        self.runtime_safe = True
        self.resident: Resident | None = None

    async def start(self) -> None:
        cure = self.adapters.get("generation")
        if (
            self.cascade
            and isinstance(self.cascade.score, LocalScorer)
            and isinstance(cure, CureAdapter)
            and os.getenv("DUNDEUNI_PRELOAD", "1") == "1"
        ):
            self.resident = Resident(self.cascade.score, cure)
            self.cascade.score = self.resident
            stride = self.adapters.get("manipulation")
            warmup = getattr(stride, "warmup", None)
            if warmup:
                try:
                    await warmup()
                except Exception:
                    # Keep the independent generation axis available.
                    logging.getLogger(__name__).exception("STRIDE warmup failed")
                    if stride:
                        stride.ready = False
            gpu_bytes = getattr(stride, "gpu_bytes", None)
            if (
                os.getenv("DUNDEUNI_MASKCLIP_CUDA") == "1"
                and gpu_bytes
                and gpu_bytes() <= 12 * 1024**3
            ):
                # 1.86 MP exhausted the deadline and stalled the next primary
                # on the 11 GiB host. Never resize the selected photograph.
                park = getattr(stride, "park_backbone", None)
                if (
                    os.getenv("DUNDEUNI_TRUFOR_LOW_MEMORY") == "1"
                    and park
                    and gpu_bytes() >= 10 * 1024**3
                    and self.settings.max_active_requests == 1
                ):
                    self.resident.park = park
                else:
                    self.resident.trufor_max_pixels = 1_000_000
            await self.resident.start()

    async def close(self) -> None:
        if self.resident and self.cascade:
            await self.resident.close()
            self.cascade.score = self.resident.local
            self.resident = None

    def ensure_ready(self, selected: list[ModelKind]) -> None:
        if not self.runtime_safe:
            raise TransportError(503, "MODEL_UNAVAILABLE")
        for kind in selected:
            adapter = self.adapters.get(kind)
            if (
                adapter is None
                or (not adapter.ready and not self.cascade)
                or adapter.kind != kind
                or not 1 <= len(adapter.model_name) <= 64
                or not 1 <= len(adapter.model_version) <= 128
            ):
                raise TransportError(503, "MODEL_UNAVAILABLE")

    def failed(self, kind: ModelKind, code: str) -> ModelResult:
        adapter = self.adapters[kind]
        return ModelResult(
            status="FAILED",
            modelName=adapter.model_name,
            modelVersion=adapter.model_version,
            policyVersion=self.settings.policy_version,
            errorCode=code,
            error=error_info(code),
        )

    async def run_model(
        self,
        kind: ModelKind,
        image: NormalizedImage,
        deadline: datetime,
        request_id: str = "",
    ) -> ModelResult:
        remaining = (deadline - self.clock()).total_seconds()
        remaining -= self.settings.response_reserve_seconds
        if remaining <= 0:
            return self.failed(kind, "REQUEST_DEADLINE_EXCEEDED")
        if not self.runtime_safe:
            return self.failed(kind, "MODEL_RUNTIME_UNAVAILABLE")
        adapter = self.adapters[kind]
        if not adapter.ready or (
            kind == "generation"
            and self.resident
            and not self.resident.available("CuRe")
        ):
            return self.failed(kind, "MODEL_RUNTIME_UNAVAILABLE")
        budget = min(remaining, self.settings.model_timeout_seconds)
        code = "MODEL_EXECUTION_FAILED"
        raw: GenerationOutput | ManipulationOutput | None = None
        started = time.monotonic()
        failure_type = ""
        try:
            # wait_for waits for cancellation cleanup. No thread executor with
            # continuing hidden work is used. The slot remains owned throughout.
            with image.image.copy() as model_image:
                if self.resident and kind == "generation":
                    raw = GenerationOutput(
                        score=await asyncio.wait_for(
                            self.resident("CuRe", model_image), budget
                        )
                    )
                else:
                    raw = await asyncio.wait_for(adapter.infer(model_image), budget)
            if (deadline - self.clock()).total_seconds() <= (
                self.settings.response_reserve_seconds
            ):
                raise ModelFailure("REQUEST_DEADLINE_EXCEEDED")
            if time.monotonic() - started >= budget:
                raise ModelFailure("MODEL_TIMEOUT")
            result = make_success(
                kind,
                adapter.model_name,
                adapter.model_version,
                raw,
                image.image.size,
                image.alpha_composited,
                self.settings,
            )
            if (deadline - self.clock()).total_seconds() <= (
                self.settings.response_reserve_seconds
            ):
                raise ModelFailure("REQUEST_DEADLINE_EXCEEDED")
            if os.getenv("DUNDEUNI_QA_TIMING") == "1":
                logging.getLogger("uvicorn.error").info(
                    "Primary request=%s model=%s elapsed_ms=%d",
                    request_id,
                    adapter.model_name,
                    round((time.monotonic() - started) * 1000),
                )
            return result
        except asyncio.TimeoutError:
            code = (
                "REQUEST_DEADLINE_EXCEEDED" if remaining <= budget else "MODEL_TIMEOUT"
            )
        except MemoryError:
            code = "MODEL_OUT_OF_MEMORY"
        except ModelFailure as exc:
            code = exc.code
        except Exception as exc:
            failure_type = type(exc).__name__
            code = "MODEL_EXECUTION_FAILED"
        finally:
            if isinstance(raw, ManipulationOutput):
                for output_image in (raw.map, raw.conf):
                    if isinstance(output_image, Image.Image):
                        output_image.close()
        logger = logging.getLogger(__name__)
        logger.warning(
            "Inference failed request=%s model=%s code=%s type=%s elapsed_ms=%d",
            request_id, adapter.model_name, code, failure_type,
            (time.monotonic() - started) * 1000,
        )
        try:
            recovered = await adapter.recover()
            self.runtime_safe = self.runtime_safe and recovered
        except Exception as exc:
            self.runtime_safe = False
            logger.error("Recovery exception type=%s", type(exc).__name__)
        logger.warning(
            "Recovery request=%s model=%s runtime_safe=%s",
            request_id, adapter.model_name, self.runtime_safe,
        )
        return self.failed(kind, code)

    async def analyze(
        self,
        request_id: str,
        fields: dict[str, str],
        selected: list[ModelKind],
        deadline: datetime,
        image: NormalizedImage,
    ) -> Envelope:
        results: dict[ModelKind, ModelResult] = {}
        if self.cascade and len(selected) > 1:
            # Run both primary checks before either optional second opinion.
            # Both finish cleanup before admission releases this request.
            pending = [
                self.run_model(kind, image, deadline, request_id) for kind in selected
            ]
            outputs = await asyncio.gather(*pending)
            results = dict(zip(selected, outputs))
        else:
            for kind in selected:
                results[kind] = await self.run_model(kind, image, deadline, request_id)
        failures = sum(r.status == "FAILED" for r in results.values())
        status: Literal["COMPLETED", "PARTIAL_FAILED", "FAILED"] = "COMPLETED"
        if failures:
            status = "FAILED" if failures == len(selected) else "PARTIAL_FAILED"
        source_type: Literal["IMAGE", "SCREEN_CROP"] = (
            "IMAGE" if fields["sourceType"] == "IMAGE" else "SCREEN_CROP"
        )
        envelope = Envelope(
            requestId=request_id,
            analysisId=fields["analysisId"],
            elementId=fields["elementId"],
            sourceType=source_type,
            requestedModels=selected,
            status=status,
            analysisImage=image.metadata,
            generation=results.get("generation"),
            manipulation=results.get("manipulation"),
            overallResult=make_overall_result(
                results.get("generation"), results.get("manipulation")
            ),
            completedAt=timestamp(self.clock()),
        )
        if self.cascade:
            if self.resident:
                release = getattr(
                    self.adapters.get("manipulation"), "release_cache", None
                )
                if release:
                    release()
            updated = await self.cascade.apply(
                envelope,
                image.image,
                deadline,
                self.settings.response_reserve_seconds,
                runtime_safe=self.runtime_safe,
            )
            updated.completedAt = timestamp(self.clock())
            if (
                len(json.dumps(updated.model_dump(), ensure_ascii=False).encode())
                <= self.settings.max_response_bytes
            ):
                envelope = updated
        encoded = json.dumps(envelope.model_dump(), ensure_ascii=False).encode("utf-8")
        if len(encoded) > self.settings.max_response_bytes:
            raise TransportError(500, "INTERNAL_ERROR")
        return envelope
