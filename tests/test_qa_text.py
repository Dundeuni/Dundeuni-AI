import httpx
import pytest
from conftest import request_parts
from starlette.testclient import TestClient

from image_analysis.app import ENDPOINT, create_app
from image_analysis.qa_text import PATH


def test_qa_text_is_opt_in(monkeypatch):
    monkeypatch.delenv("DUNDEUNI_QA_TEXT_ROUTES", raising=False)
    assert TestClient(create_app()).post(PATH).status_code == 404


def test_qa_text_only_accepts_json(monkeypatch):
    monkeypatch.setenv("DUNDEUNI_QA_TEXT_ROUTES", "1")
    client = TestClient(create_app())
    headers = {"Authorization": "Bearer test"}
    assert client.post(PATH, json={}).status_code == 401
    assert client.post(PATH + "/image", headers=headers).status_code == 404
    assert client.post(PATH, headers=headers, content=b"png").status_code == 415
    assert client.post(PATH, headers=headers, json="x" * 65536).status_code == 413


@pytest.mark.parametrize("status", [200, 401, 503])
def test_text_contract(monkeypatch, status):
    monkeypatch.setenv("DUNDEUNI_QA_TEXT_ROUTES", "1")

    async def post(self, url, headers, content):
        assert url == "http://127.0.0.1:8767" + PATH
        assert headers == {
            "authorization": "Bearer test",
            "content-type": "application/json",
        }
        assert content == b'{"text":"hello"}'
        return httpx.Response(status, json={"ocrUsed": False})

    monkeypatch.setattr(httpx.AsyncClient, "post", post)
    result = TestClient(create_app()).post(
        PATH,
        headers={"Authorization": "Bearer test", "X-Other": "ignored"},
        json={"text": "hello"},
    )
    assert result.status_code == status
    assert result.json() == {"ocrUsed": False}


@pytest.mark.parametrize(
    "error, status", [(httpx.ConnectError, 502), (httpx.ReadTimeout, 504)]
)
def test_image_route_survives_text_failure(monkeypatch, headers, error, status):
    monkeypatch.setenv("DUNDEUNI_QA_TEXT_ROUTES", "1")

    async def unavailable(self, url, **kwargs):
        assert kwargs["headers"]["x-request-id"] == headers["X-Request-ID"]
        raise error("text server unavailable")

    monkeypatch.setattr(httpx.AsyncClient, "post", unavailable)
    with TestClient(create_app(), client=("127.0.0.1", 5050)) as client:
        result = client.post(PATH, headers=headers, json={"text": "hello"})
        assert result.status_code == status
        image = client.post(ENDPOINT, headers=headers, files=request_parts())
        assert image.status_code == 200
        assert image.json()["status"] == "COMPLETED"
