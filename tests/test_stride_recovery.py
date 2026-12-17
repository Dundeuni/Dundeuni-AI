import asyncio

import pytest
from conftest import request_headers, request_parts
from PIL import Image
from starlette.testclient import TestClient

from image_analysis.adapters import GenerationOutput, ManipulationOutput, MockAdapter
from image_analysis.app import ENDPOINT, create_app
from image_analysis.config import Settings


def test_quarantine_is_visible_even_with_ready_models():
    app = create_app(Settings(mode="CURE_STRIDE"))
    with TestClient(app) as client:
        assert client.get("/healthz").json()["ready"]
        app.state.service.runtime_safe = False
        assert not client.get("/healthz").json()["ready"]


@pytest.mark.parametrize("fault", ["timeout", "oom", "bad_probe", "bad_cuda"])
def test_stride_next_request_requires_successful_recovery(monkeypatch, fault):
    torch = pytest.importorskip("torch")
    from image_analysis.stride_adapter import StrideAdapter

    adapter = StrideAdapter.__new__(StrideAdapter)
    adapter.ready = True
    adapter.model_version = "stride-recovery-test"
    calls = []

    def sync():
        if fault == "bad_cuda":
            raise RuntimeError("CUDA context unhealthy")

    def predict(image):
        calls.append(image.size)
        if len(calls) == 1:
            if fault == "timeout":
                raise asyncio.TimeoutError()
            raise MemoryError()
        if fault == "bad_probe":
            raise ValueError("probe failed")
        return ManipulationOutput(
            0.8, Image.new("F", image.size, 0.8), None, (image.height, image.width)
        )

    monkeypatch.setattr(torch.cuda, "synchronize", sync)
    monkeypatch.setattr(adapter, "release_cache", lambda: None)
    monkeypatch.setattr(adapter, "_predict", predict)

    class Generation(MockAdapter):
        async def infer(self, image):
            return GenerationOutput(score=0.99)

    app = create_app(
        Settings(mode="CURE_STRIDE"),
        adapters={"generation": Generation("generation"), "manipulation": adapter},
    )
    with TestClient(app, client=("127.0.0.1", 5050)) as client:

        def submit():
            return client.post(
                ENDPOINT, headers=request_headers(), files=request_parts()
            )

        first = submit().json()
        assert first["status"] == "PARTIAL_FAILED"
        assert first["generation"]["status"] == "SUCCEEDED"
        assert first["manipulation"]["status"] == "FAILED"
        recovered = fault in ("timeout", "oom")
        assert client.get("/healthz").json()["ready"] is recovered
        second = submit()
        if recovered:
            assert second.json()["status"] == "COMPLETED"
            assert calls == [(64, 48), (512, 512), (64, 48)]
        else:
            assert second.status_code == 503
            assert second.json()["error"]["code"] == "MODEL_UNAVAILABLE"
