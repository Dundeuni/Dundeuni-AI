"""Optional second opinions on the exact normalized primary input."""

from __future__ import annotations

import asyncio
import hashlib
import json
import os
import tempfile
import time
from collections.abc import Awaitable, Callable
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any, Optional

from PIL import Image

from image_analysis.schemas import ContractModel, Envelope, ModelKind
from image_analysis.trufor import TruForAdapter

PATHS = {"generation": ("C21",), "manipulation": ("TruFor", "F203")}
VERSIONS = {
    "C21": "c21f06af8b3bc5e0",
    "TruFor": "TruFor-ph3-244f7a046f6ec569ca7f",
    "F203": "f203a8ba7fb3b64f",
}
WARN = {
    "generation": "AI_GENERATED_SUSPECTED",
    "manipulation": "MANIPULATION_SUSPECTED",
}
CLEAR = {
    "generation": "NO_CLEAR_GENERATION_SIGNAL",
    "manipulation": "NO_CLEAR_MANIPULATION_SIGNAL",
}


class Evidence(ContractModel):
    model: str
    version: str
    status: str
    score: Optional[float] = None
    threshold: Optional[float] = None
    elapsedMs: int = 0


class Verdict(ContractModel):
    finalDecision: str
    warningModel: Optional[str]
    stages: list[Evidence]


class Recheck(ContractModel):
    version: str = "recheck-v1"
    policyHash: Optional[str]
    requestId: str
    analysisId: str
    elementId: str
    inputSha256: str
    sourceType: str
    axes: dict[ModelKind, Verdict]


class RecheckedEnvelope(Envelope):
    recheck: Recheck


def recheck_python(root: Path) -> Path:
    override = os.getenv("DUNDEUNI_RECHECK_PYTHON")
    if override:
        return Path(override).absolute()
    return root / ".venv" / ("Scripts/python.exe" if os.name == "nt" else "bin/python")


class LocalScorer:
    # Cold lab process took 40.09 s on this host, before response delivery.
    minimum_f203_ms = 41000

    def __init__(self, root: Path | None, lab: Path | None) -> None:
        self.lab = lab.resolve() if lab else None
        self.root = root
        self.trufor: TruForAdapter | None = None

    async def __call__(self, name: str, image: Image.Image) -> float:
        if name == "TruFor":
            if not self.root:
                raise RuntimeError("Missing TruFor runtime")
            if self.trufor is None:
                self.trufor = await asyncio.to_thread(TruForAdapter, self.root)
            if not self.trufor.matches_recheck(VERSIONS[name]):
                raise RuntimeError("Unrecognized TruFor runtime")
            result = await self.trufor.infer(image)
            try:
                return result.score
            finally:
                result.map.close()
                if result.conf is not None:
                    result.conf.close()
        if not self.lab:
            raise RuntimeError("Missing lab runtime")
        with tempfile.TemporaryDirectory(prefix="recheck-") as folder:
            source = Path(folder) / "image.png"
            target = Path(folder) / "score.json"
            image.save(source)
            env = dict(
                os.environ,
                HF_HUB_OFFLINE="1",
                TRANSFORMERS_OFFLINE="1",
                NO_ALBUMENTATIONS_UPDATE="1",
                PYTHONDONTWRITEBYTECODE="1",
            )
            env.pop("DUNDEUNI_AI_SERVICE_TOKEN", None)
            process = await asyncio.create_subprocess_exec(
                str(recheck_python(self.lab)),
                "-I",
                "-B",
                str(Path(__file__).with_name("recheck_worker.py")),
                str(self.lab),
                name,
                str(source),
                str(target),
                env=env,
                stdout=asyncio.subprocess.DEVNULL,
                stderr=asyncio.subprocess.DEVNULL,
            )
            try:
                if await process.wait():
                    raise RuntimeError("Recheck failed")
                value = json.loads(target.read_bytes())
                if type(value) not in (int, float):
                    raise ValueError("Invalid worker output")
                return float(value)
            finally:
                if process.returncode is None:
                    process.kill()
                    await process.wait()


class Cascade:
    def __init__(
        self,
        score: Callable[[str, Image.Image], Awaitable[float]],
        profiles: dict[str, Any],
        clock: Callable[[], datetime],
    ) -> None:
        self.score = score
        self.profiles = profiles
        self.clock = clock
        self.policy_hash: str | None = None

    @classmethod
    def configured(cls, clock: Callable[[], datetime]) -> Cascade | None:
        if os.getenv("DUNDEUNI_RECHECK") != "1":
            return None
        # No implicit mapping of gallery, Instagram or Google Photos to SCREEN_CROP.
        profiles = {}
        path = os.getenv("DUNDEUNI_RECHECK_POLICY")
        policy_hash = None
        if path:
            try:
                raw = Path(path).read_bytes()
                digest = hashlib.sha256(raw).hexdigest()
                if digest == os.getenv("DUNDEUNI_RECHECK_POLICY_SHA256"):
                    parsed = json.loads(raw)
                    if (
                        isinstance(parsed, dict)
                        and parsed.get("schema") == "recheck-v1"
                    ):
                        profiles = {
                            route: policy["models"]
                            for route, policy in parsed.items()
                            if route in ("IMAGE", "SCREEN_CROP")
                            and isinstance(policy, dict)
                            and (
                                policy.get("scope") == "all-inputs-for-source"
                                or (
                                    policy.get("scope") == "local-evaluation"
                                    and os.getenv("DUNDEUNI_RECHECK_EVALUATION") == "1"
                                )
                            )
                            and isinstance(policy.get("models"), dict)
                        }
                        policy_hash = digest
            except (OSError, ValueError):
                # Invalid optional policy cannot disable primary detection.
                pass
        root = os.getenv("DUNDEUNI_TRUFOR_ROOT")
        lab = os.getenv("DUNDEUNI_RECHECK_ASSETS") or os.getenv(
            "DUNDEUNI_FORENSICS_LAB"
        )
        cascade = cls(
            LocalScorer(Path(root) if root else None, Path(lab) if lab else None),
            profiles,
            clock,
        )
        cascade.policy_hash = policy_hash
        return cascade

    async def apply(
        self,
        envelope: Envelope,
        image: Image.Image,
        deadline: datetime,
        reserve: float,
        *,
        runtime_safe: bool = True,
    ) -> RecheckedEnvelope:
        cutoff = deadline - timedelta(seconds=max(1.0, reserve))
        profile = self.profiles.get(envelope.sourceType, {})
        if not isinstance(profile, dict):
            profile = {}

        async def run_axis(kind: ModelKind) -> Verdict:
            first = getattr(envelope, kind)
            valid = first.status == "SUCCEEDED"
            warning = (
                first.modelName if valid and first.decision == WARN[kind] else None
            )
            proceed = valid and first.decision == CLEAR[kind]
            stages = []
            for name in PATHS[kind]:
                stage = Evidence(model=name, version=VERSIONS[name], status="SKIPPED")
                stages.append(stage)
                if not proceed:
                    continue
                proceed = False
                available = getattr(self.score, "available", None)
                if not runtime_safe or (available and not available(name)):
                    stage.status = "RUNTIME_UNAVAILABLE"
                    continue
                limit = 2_200_000
                if name == "TruFor":
                    limit = min(limit, getattr(self.score, "trufor_max_pixels", limit))
                if image.width * image.height > limit or max(image.size) > 4096:
                    stage.status = "MEMORY_GUARD"
                    continue
                rule = profile.get(name, {})
                if not isinstance(rule, dict):
                    rule = {}
                budget = (cutoff - self.clock()).total_seconds()
                required = rule.get("coldBudgetMs") if name == "F203" else 1
                if name == "F203" and getattr(self.score, "resident", False):
                    required = rule.get("warmBudgetMs", required)
                if (
                    type(required) is not int
                    or required <= 0
                    or budget * 1000 <= required
                ):
                    stage.status = "NO_BUDGET"
                    continue
                if name == "F203" and budget * 1000 <= getattr(
                    self.score, "minimum_f203_ms", 0
                ):
                    stage.status = "NO_BUDGET"
                    continue
                started = time.monotonic()
                try:
                    value = await asyncio.wait_for(self.score(name, image), budget)
                    if self.clock() >= cutoff or time.monotonic() - started >= budget:
                        raise asyncio.TimeoutError()
                    if type(value) not in (int, float) or not 0 <= value <= 1:
                        raise ValueError("Invalid score")
                    stage.score = value
                    threshold = rule.get("threshold")
                    if (
                        rule.get("scoreOnly", False) is not False
                        or rule.get("version") != stage.version
                        or not isinstance(rule.get("validationId"), str)
                        or not rule["validationId"].strip()
                        or not isinstance(threshold, (int, float))
                        or isinstance(threshold, bool)
                        or not 0 <= threshold <= 1
                    ):
                        stage.status = "SCORE_ONLY"
                    elif value >= threshold:
                        stage.threshold = threshold
                        stage.status = "WARNING"
                        warning = name
                    else:
                        stage.threshold = threshold
                        stage.status = "CLEAR"
                        proceed = True
                except asyncio.TimeoutError:
                    stage.status = "TIMEOUT"
                except Exception:
                    stage.status = "FAILED"
                finally:
                    stage.elapsedMs = round((time.monotonic() - started) * 1000)
            decision = (
                WARN[kind] if warning else CLEAR[kind] if proceed else "INCONCLUSIVE"
            )
            return Verdict(finalDecision=decision, warningModel=warning, stages=stages)

        # Primary results already exist. CPU C21 cannot consume TruFor's slot.
        verdicts = await asyncio.gather(
            *(run_axis(k) for k in envelope.requestedModels)
        )
        axes = dict(zip(envelope.requestedModels, verdicts))
        evidence = Recheck(
            policyHash=self.policy_hash,
            requestId=envelope.requestId,
            analysisId=envelope.analysisId,
            elementId=envelope.elementId,
            sourceType=envelope.sourceType,
            inputSha256=envelope.analysisImage.inputSha256,
            axes=axes,
        )
        return RecheckedEnvelope(**envelope.model_dump(), recheck=evidence)
