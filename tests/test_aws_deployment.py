import hashlib
import json
import os
from zipfile import ZipFile

import httpx
import pytest

from deploy.aws import prepare, smoke
from image_analysis import trufor
from image_analysis.cure import worker_python


@pytest.mark.parametrize(
    "name",
    ["../outside", "baseline/../a", "/root", "C:/absolute", r"lab\escape", "a//b"],
)
def test_archive_path(name):
    with pytest.raises(ValueError):
        prepare.validate_name(name)


def test_select_assets_and_verify(tmp_path):
    for bad in (False, True):
        path = tmp_path / "assets.zip"
        with ZipFile(path, "w") as z:
            paths = ["baseline/weights/w", "server/src/api.py"]
            for name in paths:
                z.writestr(name, b"asset")
            digest = hashlib.sha256(b"bad" if bad else b"asset").hexdigest()
            z.writestr(
                "checksums/a.sha256", "".join(f"{digest}  {name}\n" for name in paths)
            )
        if bad:
            with pytest.raises(ValueError, match="Checksum"):
                prepare.unpack(path, tmp_path / "bad", set())
        else:
            prepare.unpack(path, tmp_path, set())
            assert (tmp_path / paths[0]).read_bytes() == b"asset"
            assert not (tmp_path / paths[1]).exists()


def test_preserve_existing(tmp_path):
    with pytest.raises(FileExistsError):
        prepare.install(tmp_path, tmp_path)


def test_release_binding(tmp_path, monkeypatch):
    model = object.__new__(trufor.TruForAdapter)
    model.root = tmp_path
    model.model_version = "different-environment"
    model.worker = tmp_path / "worker.py"
    model.worker.write_bytes(b"worker\r\n")
    root = tmp_path / "third_party/TruFor/TruFor_train_test"
    config = "lib/config/trufor_ph3.yaml"
    (root / config).parent.mkdir(parents=True)
    (root / config).write_bytes(b"config")
    binding = json.dumps(
        {config: trufor.digest(root / config)}, sort_keys=True
    ).encode()
    monkeypatch.setattr(trufor, "RELEASE_SOURCE", hashlib.sha256(binding).hexdigest())
    monkeypatch.setattr(
        trufor, "RELEASE_WORKER", hashlib.sha256(b"worker\n").hexdigest()
    )
    version = "TruFor-ph3-244f7a046f6ec569ca7f"
    monkeypatch.delenv("DUNDEUNI_TRUFOR_ARCHIVE", raising=False)
    assert not model.matches_recheck(version)
    monkeypatch.setenv("DUNDEUNI_TRUFOR_ARCHIVE", "1")
    assert model.matches_recheck(version)
    assert not model.matches_recheck("unapproved")
    (root / "extra.py").touch()
    assert not model.matches_recheck(version)


def test_python_path(tmp_path):
    assert worker_python(tmp_path) == tmp_path / (
        "Scripts/python.exe" if os.name == "nt" else "bin/python"
    )


def test_health():
    flags = dict(CuRe=True, C21=True, TruFor=True, F203=True)
    image = dict(
        mode="CURE_STRIDE",
        ready=True,
        selectedModels=list(smoke.AXES),
        residentModels=flags,
    )
    text = dict(status="ready", device="cpu")
    assert smoke.ready(image, text)
    flags["F203"] = False
    assert not smoke.ready(image, text)


def test_timeout_is_reported(tmp_path):
    p = tmp_path / "sample.jpg"
    p.write_bytes(b"qa")
    with httpx.Client(
        base_url=smoke.BASE,
        transport=httpx.MockTransport(lambda r: httpx.Response(503)),
    ) as client:
        row = smoke.image_test(client, p, "IMAGE", 15)
    assert not row["ok"] and row["http"] == 503


def test_smoke_against_api(tmp_path, monkeypatch):
    from conftest import image_bytes, request_headers
    from starlette.testclient import TestClient

    from image_analysis.adapters import MockAdapter
    from image_analysis.app import create_app
    from image_analysis.recheck import VERSIONS, Cascade
    from image_analysis.service import utc_now

    models = {}
    for kind, name, value in [
        ("generation", "CuRe", -3),
        ("manipulation", "STRIDE", 0.1),
    ]:
        adapter = MockAdapter(kind, value=value)
        adapter.model_name = name
        models[kind] = adapter
    app = create_app(adapters=models)

    async def score(name, image):
        return 0.1

    rules = {
        k: dict(version=v, validationId="test", threshold=0.5, coldBudgetMs=100)
        for k, v in VERSIONS.items()
    }
    cascade = Cascade(score, {"IMAGE": rules}, utc_now)
    cascade.policy_hash = "a" * 64
    monkeypatch.setenv("DUNDEUNI_RECHECK_POLICY_SHA256", cascade.policy_hash)
    monkeypatch.setenv("DUNDEUNI_QA_TIMING", "1")
    app.state.service.cascade = cascade
    p = tmp_path / "test.png"
    p.write_bytes(image_bytes())
    with TestClient(
        app, client=("127.0.0.1", 5050), headers=request_headers()
    ) as client:
        row = smoke.image_test(client, p, "IMAGE", 15)
        assert row["ok"], row
        assert row["axes"]["manipulation"]["stages"][-1]["status"] == "CLEAR"
