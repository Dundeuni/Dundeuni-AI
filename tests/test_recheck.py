import asyncio
import hashlib
from pathlib import Path

import pytest
from conftest import image_bytes, request_headers, request_parts
from starlette.testclient import TestClient

from image_analysis.adapters import MockAdapter
from image_analysis.app import ENDPOINT, create_app
from image_analysis.recheck import VERSIONS, Cascade
from image_analysis.service import utc_now


def request(
    first,
    second,
    scores,
    cold=1000,
    route="IMAGE",
    failed=None,
    unavailable=None,
    overrides=None,
    profiles=None,
):
    models = {}
    for kind, name, value in [
        ("generation", "CuRe", first),
        ("manipulation", "STRIDE", second),
    ]:
        adapter = MockAdapter(
            kind, value=value, failure="MODEL_TIMEOUT" if failed == kind else None
        )
        adapter.ready = kind != unavailable
        adapter.model_name = name
        models[kind] = adapter
    app = create_app(adapters=models)
    calls = []

    async def score(name, image):
        assert image.size == (64, 48)
        calls.append(name)
        value = scores[name]
        if isinstance(value, Exception):
            raise value
        return value

    rules = {
        k: dict(version=v, validationId="test", threshold=0.5, coldBudgetMs=cold)
        for k, v in VERSIONS.items()
    }
    rules.update(overrides or {})
    app.state.service.cascade = Cascade(score, profiles if profiles is not None else {"IMAGE": rules}, utc_now)
    data = image_bytes()
    headers = request_headers()
    response = TestClient(app, client=("127.0.0.1", 5050)).post(
        ENDPOINT,
        headers=headers,
        files=request_parts(data, fields={"sourceType": route}),
    )
    assert response.status_code == 200
    body = response.json()
    extra = body["recheck"]
    assert extra["inputSha256"] == hashlib.sha256(data).hexdigest()
    assert extra["requestId"] == headers["X-Request-ID"]
    assert extra["elementId"] == body["elementId"]
    return body, extra["axes"], calls


def test_primary_warnings_stop_both_axes():
    body, axes, calls = request(4, 1, {})
    assert not calls
    assert axes["generation"]["warningModel"] == "CuRe"
    assert axes["manipulation"]["warningModel"] == "STRIDE"
    assert body["manipulation"]["localization"]["coordinateSpace"] == "ANALYSIS_IMAGE"


@pytest.mark.parametrize("second,expected", [(0.7, "TruFor"), (0.2, "F203")])
def test_supplemental_warnings_preserve_primary(second, expected):
    body, axes, calls = request(-3, 0.1, {"C21": 0.5, "TruFor": second, "F203": 0.6})
    assert calls[-1] == expected
    assert axes["generation"]["warningModel"] == "C21"
    assert axes["manipulation"]["warningModel"] == expected
    assert body["manipulation"]["decision"] == "NO_CLEAR_MANIPULATION_SIGNAL"
    assert body["manipulation"]["rawScore"] == {"score": 0.1}


@pytest.mark.parametrize(
    "error,state",
    [
        (ValueError(), "FAILED"),
        (asyncio.TimeoutError(), "TIMEOUT"),
        (float("nan"), "FAILED"),
    ],
)
def test_failed_second_never_unlocks_third(error, state):
    _, axes, calls = request(4, 0.1, {"TruFor": error})
    assert calls == ["TruFor"]
    assert axes["generation"]["warningModel"] == "CuRe"
    stages = axes["manipulation"]["stages"]
    assert stages[0]["score"] is None and stages[0]["status"] == state
    assert stages[1]["status"] == "SKIPPED"


def test_third_guard_and_unqualified_route():
    _, axes, calls = request(4, 0.1, {"TruFor": 0.2}, cold=50000)
    assert calls == ["TruFor"]
    assert axes["manipulation"]["stages"][1]["status"] == "NO_BUDGET"
    _, axes, calls = request(
        -4, 0.1, {"TruFor": 0.99, "C21": 0.99}, route="SCREEN_CROP"
    )
    assert calls == ["C21", "TruFor"]
    for axis in axes.values():
        assert axis["finalDecision"] == "INCONCLUSIVE"
        assert axis["stages"][0]["status"] == "SCORE_ONLY"


def test_one_axis_failed():
    _, axes, calls = request(-4, 0.1, {"TruFor": 0.8}, failed="generation")
    assert calls == ["TruFor"]
    assert axes["manipulation"]["warningModel"] == "TruFor"


def test_unavailable_primary_and_other_axis_warning():
    body, axes, calls = request(4, 0.1, {}, unavailable="manipulation")
    assert calls == []
    assert body["status"] == "PARTIAL_FAILED"
    assert body["manipulation"]["rawScore"] is None
    assert axes["generation"]["warningModel"] == "CuRe"
    assert axes["manipulation"]["finalDecision"] == "INCONCLUSIVE"


def test_recheck_fault_cannot_silence_other_axis():
    _, axes, _ = request(-4, 0.1, {"C21": RuntimeError(), "TruFor": 0.7})
    assert axes["generation"]["finalDecision"] == "INCONCLUSIVE"
    assert axes["manipulation"]["warningModel"] == "TruFor"


def test_untrusted_optional_profile(monkeypatch, tmp_path):
    monkeypatch.setenv("DUNDEUNI_RECHECK", "1")
    monkeypatch.setenv("DUNDEUNI_RECHECK_POLICY", str(tmp_path / "absent"))
    cascade = Cascade.configured(utc_now)
    assert cascade.profiles == {} and cascade.policy_hash is None


def test_profile_cannot_reuse_a_google_photos_threshold_for_all_screens(
    monkeypatch, tmp_path
):
    import json

    path = tmp_path / "policy.json"
    policy = {
        "schema": "recheck-v1",
        "SCREEN_CROP": {
            "scope": "google-photos",
            "models": {"TruFor": {"threshold": 0.94325}},
        },
    }
    path.write_text(json.dumps(policy), encoding="utf8")
    monkeypatch.setenv("DUNDEUNI_RECHECK", "1")
    monkeypatch.setenv("DUNDEUNI_RECHECK_POLICY", str(path))
    monkeypatch.setenv(
        "DUNDEUNI_RECHECK_POLICY_SHA256", hashlib.sha256(path.read_bytes()).hexdigest()
    )
    assert Cascade.configured(utc_now).profiles == {}
    policy["SCREEN_CROP"]["scope"] = "all-inputs-for-source"
    path.write_text(json.dumps(policy), encoding="utf8")
    assert Cascade.configured(utc_now).profiles == {}
    monkeypatch.setenv(
        "DUNDEUNI_RECHECK_POLICY_SHA256", hashlib.sha256(path.read_bytes()).hexdigest()
    )
    assert "SCREEN_CROP" in Cascade.configured(utc_now).profiles


def test_non_warning_primary_hold_never_starts_recheck():
    _, axes, calls = request(0, 1, {})
    assert calls == []
    assert axes["generation"]["finalDecision"] == "INCONCLUSIVE"
    assert axes["generation"]["stages"][0]["status"] == "SKIPPED"


def test_first_non_warning_with_memory_guard():
    models = {"manipulation": MockAdapter("manipulation", value=0.1)}
    models["manipulation"].model_name = "STRIDE"
    app = create_app(adapters=models)

    async def never(name, image):
        pytest.fail("Must not run a detector on an oversized recheck")

    app.state.service.cascade = Cascade(never, {}, utc_now)
    response = TestClient(app, client=("127.0.0.1", 5050)).post(
        ENDPOINT,
        headers=request_headers(),
        files=request_parts(
            image_bytes(size=(1500, 1500)), fields={"models": "MANIPULATION"}
        ),
    )
    assert response.status_code == 200, response.text[:200]
    axis = response.json()["recheck"]["axes"]["manipulation"]
    assert axis["finalDecision"] == "INCONCLUSIVE"
    assert [s["status"] for s in axis["stages"]] == ["MEMORY_GUARD", "SKIPPED"]


def test_dual_primaries_share_deadline_without_waiting_for_cure_startup():
    class Overlap(MockAdapter):
        async def infer(self, image):
            if self.kind == "generation":
                self.started = asyncio.Event()
                await asyncio.wait_for(self.started.wait(), 1)
            else:
                generation.started.set()
            return await super().infer(image)

    generation = Overlap("generation", value=4)
    generation.model_name = "CuRe"
    manipulation = Overlap("manipulation", value=1)
    manipulation.model_name = "STRIDE"
    app = create_app(adapters={"generation": generation, "manipulation": manipulation})
    app.state.service.cascade = Cascade(None, {}, utc_now)
    body = (
        TestClient(app, client=("127.0.0.1", 5050))
        .post(ENDPOINT, headers=request_headers(), files=request_parts())
        .json()
    )
    assert body["status"] == "COMPLETED"
    assert body["recheck"]["axes"]["generation"]["warningModel"] == "CuRe"
    assert body["recheck"]["axes"]["manipulation"]["warningModel"] == "STRIDE"


def test_local_policy_requires_consent_and_digest(monkeypatch):
    policy = Path(__file__).resolve().parents[1] / "docs/image-recheck-evaluation.json"
    monkeypatch.setenv("DUNDEUNI_RECHECK", "1")
    monkeypatch.setenv("DUNDEUNI_RECHECK_POLICY", str(policy))
    monkeypatch.delenv("DUNDEUNI_RECHECK_EVALUATION", raising=False)
    digest = hashlib.sha256(policy.read_bytes()).hexdigest()
    monkeypatch.setenv("DUNDEUNI_RECHECK_POLICY_SHA256", digest)
    assert Cascade.configured(utc_now).profiles == {}
    monkeypatch.setenv("DUNDEUNI_RECHECK_EVALUATION", "1")
    profiles = Cascade.configured(utc_now).profiles
    assert set(profiles) == {"IMAGE", "SCREEN_CROP"}
    scores = {"C21": 0.99, "TruFor": 0.8}
    _, axes, _ = request(-3, 0.1, scores, route="SCREEN_CROP", profiles=profiles)
    assert axes["generation"]["stages"][0]["status"] == "SCORE_ONLY"
    assert axes["generation"]["warningModel"] is None
    assert axes["manipulation"]["warningModel"] == "TruFor"
    _, axes, _ = request(-3, 0.1, scores, profiles=profiles)
    assert axes["generation"]["warningModel"] == "C21"
    monkeypatch.setenv("DUNDEUNI_RECHECK_POLICY_SHA256", "0" * 64)
    assert Cascade.configured(utc_now).profiles == {}
