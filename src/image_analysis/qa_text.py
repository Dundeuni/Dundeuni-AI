"""Share the QA listener with the local text service. OCR stays in BE."""

import anyio
import httpx
from fastapi import FastAPI, Request, Response

PATH = "/internal/v1/text-analyses"


def register_text_analysis(app: FastAPI) -> None:
    @app.post(PATH)
    async def analyze_text(request: Request) -> Response:
        # The text service checks its own bearer token and validates the JSON.
        if len(request.headers.getlist("authorization")) != 1:
            return Response(status_code=401, headers={"WWW-Authenticate": "Bearer"})
        if request.query_params or len(request.headers.getlist("x-request-id")) > 1:
            return Response(status_code=400)
        if (
            request.headers.get("content-type", "").split(";")[0].strip().lower()
            != "application/json"
        ):
            return Response(status_code=415)
        headers = {
            k: request.headers[k]
            for k in ("authorization", "content-type", "x-request-id")
            if k in request.headers
        }
        body = bytearray()
        try:
            with anyio.fail_after(28):
                async for chunk in request.stream():
                    if len(body) + len(chunk) > 65536:
                        return Response(status_code=413)
                    body.extend(chunk)
                async with httpx.AsyncClient(trust_env=False, timeout=27) as client:
                    result = await client.post(
                        "http://127.0.0.1:8767" + PATH,
                        headers=headers,
                        content=bytes(body),
                    )
        except (TimeoutError, httpx.TimeoutException):
            return Response(status_code=504)
        except httpx.HTTPError:
            return Response(status_code=502)
        outgoing = {"Cache-Control": "no-store"}
        for key in ("content-type", "x-request-id", "www-authenticate"):
            if key in result.headers:
                outgoing[key] = result.headers[key]
        return Response(
            result.content, status_code=result.status_code, headers=outgoing
        )
