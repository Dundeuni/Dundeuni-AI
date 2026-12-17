"""Text-only implementation of the existing text-risk-1.0 JSON contract."""
from contextlib import asynccontextmanager
import hmac
import logging
import os
from typing import Annotated
from uuid import UUID, uuid4

from fastapi import Depends, FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer
from pydantic import BaseModel, ConfigDict, Field, field_validator
from starlette.concurrency import run_in_threadpool

from .service import ServiceError, TextService
from .schemas import TextRiskResponse


logger = logging.getLogger("ax_text.api")
bearer = HTTPBearer(auto_error=False)
API_PATH = "/internal/v1/text-analyses"


class TextInput(BaseModel):
    model_config = ConfigDict(extra="forbid")
    text: str = Field(min_length=1, max_length=4000, strict=True)
    analysisId: UUID | None = None
    elementId: UUID | None = None

    @field_validator("text")
    @classmethod
    def nonblank(cls, value):
        if not value.strip():
            raise ValueError("Text must not be blank")
        return value


class BodyLimit:
    def __init__(self, app, limit=32 * 1024):
        self.app, self.limit = app, limit

    async def __call__(self, scope, receive, send):
        if scope["type"] != "http" or scope.get("method") != "POST":
            return await self.app(scope, receive, send)
        chunks, size = [], 0
        while True:
            message = await receive()
            if message["type"] == "http.disconnect":
                return
            size += len(message.get("body", b""))
            if size > self.limit:
                request_id = scope.get("state", {}).get("request_id", str(uuid4()))
                await JSONResponse(dict(error=dict(code="REQUEST_TOO_LARGE", message="요청 본문은 최대 32 KiB입니다."),
                                        requestId=request_id), status_code=413)(scope, receive, send)
                return
            chunks.append(message)
            if not message.get("more_body", False):
                break
        iterator = iter(chunks)

        async def replay():
            try:
                return next(iterator)
            except StopIteration:
                return await receive()

        await self.app(scope, replay, send)


def validate_secret(secret):
    if not secret or len(secret) < 32 or any(c.isspace() for c in secret) or secret.startswith("CHANGE_ME"):
        raise RuntimeError("Set AI_SERVICE_TOKEN to at least 32 private non-whitespace characters")


def create_app(service_factory=None, token=None):
    @asynccontextmanager
    async def lifespan(app):
        secret = token if token is not None else os.environ.get("AI_SERVICE_TOKEN", "")
        validate_secret(secret)
        app.state.secret = secret
        app.state.service = await run_in_threadpool(service_factory or TextService)
        try:
            yield
        finally:
            del app.state.service
            app.state.secret = ""

    app = FastAPI(title="A.X31 문자 사기 위험 분석 API", version="0.1.0", lifespan=lifespan,
                  description="text-risk-1.0 JSON 호환. 원문 텍스트 입력 전용 수업 연구 구성입니다.")
    app.add_middleware(BodyLimit)

    @app.middleware("http")
    async def request_context(request, call_next):
        incoming = request.headers.get("x-request-id")
        try:
            identifier = UUID(incoming) if incoming else uuid4()
            if identifier.version != 4:
                raise ValueError("UUID4 required")
        except ValueError:
            return JSONResponse(dict(error=dict(code="INVALID_REQUEST_ID", message="X-Request-ID는 UUID v4여야 합니다."),
                                     requestId=str(uuid4())), status_code=422)
        request.state.request_id = str(identifier)
        response = await call_next(request)
        response.headers["X-Request-ID"] = str(identifier)
        return response

    @app.exception_handler(ServiceError)
    async def service_error(request, error):
        headers = {"WWW-Authenticate": "Bearer"} if error.status == 401 else {}
        if error.code == "ANALYZER_BUSY":
            headers["Retry-After"] = "2"
        return JSONResponse(dict(error=dict(code=error.code, message=error.message),
                                 requestId=request.state.request_id), status_code=error.status, headers=headers)

    @app.exception_handler(RequestValidationError)
    async def invalid_request(request, error):
        # Pydantic error details can echo private SMS content or credentials.
        return JSONResponse(dict(error=dict(code="INVALID_REQUEST", message="요청 필드와 형식을 확인해주세요."),
                                 requestId=request.state.request_id), status_code=422)

    @app.exception_handler(Exception)
    async def internal_error(request, error):
        request_id = getattr(request.state, "request_id", str(uuid4()))
        logger.error("analysis_failed request_id=%s type=%s", request_id, type(error).__name__)
        return JSONResponse(dict(error=dict(code="ANALYSIS_FAILED", message="분석을 완료하지 못했습니다."),
                                 requestId=request_id), status_code=503)

    def authorize(request: Request, credentials: Annotated[HTTPAuthorizationCredentials | None, Depends(bearer)]):
        if credentials is None or not hmac.compare_digest(credentials.credentials.encode(), request.app.state.secret.encode()):
            raise ServiceError(401, "UNAUTHORIZED", "유효한 서비스 인증이 필요합니다.")

    @app.get("/health", include_in_schema=False)
    @app.get("/healthz")
    def health(request: Request):
        service = request.app.state.service
        return dict(status="ready", modelVersion=service.model_version, device=service.device,
                    ocrWorkerAvailable=False, policyVersion=service.policy["policy_version"],
                    usageScope=service.policy["usage_scope"])

    @app.post(API_PATH, response_model=TextRiskResponse, dependencies=[Depends(authorize)])
    async def analyze_text(request: Request, body: TextInput):
        result = await run_in_threadpool(request.app.state.service.analyze_text, body.text)
        return dict(result, contractVersion="text-risk-1.0", requestId=request.state.request_id,
                    analysisId=str(body.analysisId) if body.analysisId else None,
                    elementId=str(body.elementId) if body.elementId else None, sourceType="TEXT", status="COMPLETED")

    return app


app = create_app()
