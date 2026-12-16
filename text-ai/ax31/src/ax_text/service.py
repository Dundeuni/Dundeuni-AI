"""A bounded text-only service; no OCR or URL visits."""
import threading
import time

from .url_advisory import apply_url_advisory
from .url_reputation import UrlReputationLookup


class ServiceError(Exception):
    def __init__(self, status, code, message):
        super().__init__(code)
        self.status, self.code, self.message = status, code, message


class TextService:
    def __init__(self, engine=None):
        if engine is None:
            from .engine import Engine
            engine = Engine()
        self.engine = engine
        self.policy = engine.policy
        self.model_version = self.policy["model_version"]
        self.device = str(engine.device)
        self.ocr_available = False
        self._gate = threading.Lock()
        # Intentionally disabled. No environment variable silently turns on
        # outbound URL lookup in this text-classification release.
        self.url_reputation = UrlReputationLookup()

    def analyze_text(self, text):
        if not isinstance(text, str) or not text.strip() or len(text) > self.policy["max_text_chars"]:
            raise ServiceError(422, "INVALID_TEXT", "본문은 공백이 아닌 1자 이상, 전체 4000자 이하여야 합니다.")
        if not self._gate.acquire(blocking=False):
            raise ServiceError(503, "ANALYZER_BUSY", "분석 중입니다. 잠시 후 다시 요청해주세요.")
        try:
            started = time.perf_counter()
            result = self.engine.predict(text)
            reasons = result["reason_codes"]
            response = dict(
                decision=result["decision"], textDecision=result["decision"],
                decisionSource="TEXT_CLASSIFIER", urlReputation=self.url_reputation.assess(text),
                riskScore=result["score"], scoreScale="0..1", scoreMeaning="UNCALIBRATED_CLASSIFIER_SCORE",
                modelName=self.policy["model_name"], modelVersion=self.model_version,
                policyVersion=self.policy["policy_version"], text=text,
                quality=dict(needsReview=bool(reasons), reasonCodes=reasons, ocrUsed=False,
                             poorOcrConfidence=False, layoutUncertain=False, contextDisagreement=False),
                evidence=[],
                limitations=["위험 점수는 실제 사기 확률이 아닙니다.",
                             "발신자·전화번호·URL의 진위는 확인하지 않습니다.",
                             "근거·설명 생성은 이 서버 구성에서 제공하지 않습니다.",
                             "원문에서 가려지거나 누락된 내용은 복원하지 않습니다.",
                             "수업·비상업 연구용이며 독립 출시 성능은 검증하지 않았습니다."],
            )
            response = apply_url_advisory(response, text)
            response["processingMs"] = (time.perf_counter() - started) * 1000
            return response
        finally:
            self._gate.release()
