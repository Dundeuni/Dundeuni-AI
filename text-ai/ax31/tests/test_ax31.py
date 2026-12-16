from uuid import uuid4

import pytest
import torch
from fastapi.testclient import TestClient

from ax_text.api import create_app
from ax_text.artifacts import verify_file
from ax_text.engine import Engine
from ax_text.service import TextService
from ax_text.settings import Settings
from ax_text.windowing import combine, windows


def fake_engine(margin):
    engine = Engine.__new__(Engine)
    engine.policy = Settings.from_env().policy
    engine.device = "cpu"
    engine.prefix, engine.suffix = [1], [2]
    engine.tokenizer = lambda text, **kw: {"input_ids": list(range(len(text)))}
    engine.token_logits = lambda inputs: torch.tensor([[0.0, margin]])
    return engine


def test_windows():
    chunks = windows(list(range(1800)), 766, 96)
    weights = [c["coverage_weight"] for c in chunks]
    assert sum(weights) == pytest.approx(1800)
    assert combine([2.0] * len(chunks), weights) == pytest.approx(2.0)


def test_missing_and_corrupt(tmp_path):
    asset = tmp_path / "weights"
    with pytest.raises(ValueError):
        verify_file(asset, "0" * 64)
    asset.write_bytes(b"invalid")
    with pytest.raises(ValueError):
        verify_file(asset, "0" * 64)


@pytest.mark.parametrize("margin, expected", [(-4.15625, "normal"), (-4.15, "phishing")])
def test_text_api(margin, expected):
    engine = fake_engine(margin)
    assert engine.predict("...")["decision"] == "defer"
    token = uuid4().hex
    app = create_app(lambda: TextService(engine), token=token)
    with TestClient(app) as client:
        path = "/internal/v1/text-analyses"
        body = dict(text="문자" * 800, analysisId=str(uuid4()), elementId=str(uuid4()))
        assert client.post(path, json=body).status_code == 401
        headers = {"Authorization": f"Bearer {token}", "X-Request-ID": str(uuid4())}
        response = client.post(path, json=body, headers=headers)
        assert response.status_code == 200
        result = response.json()
        assert result["decision"] == expected
        assert result["requestId"] == headers["X-Request-ID"]
        assert result["analysisId"] == body["analysisId"]
        assert result["elementId"] == body["elementId"]
        assert result["modelVersion"] == client.get("/healthz").json()["modelVersion"]
        assert result["policyVersion"] == "ax31-context768-devfn-v1"
        assert result["quality"]["ocrUsed"] is False
