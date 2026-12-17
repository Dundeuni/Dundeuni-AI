"""QA policy regression tests through the image analysis endpoint."""

import asyncio
import json
from datetime import timedelta
from pathlib import Path

import pytest
from conftest import request_headers, request_parts
from starlette.testclient import TestClient

from image_analysis.adapters import GenerationOutput, MockAdapter
from image_analysis.app import ENDPOINT, create_app
from image_analysis.config import STRIDE_THRESHOLD, Settings
from image_analysis.recheck import CLEAR, WARN, Cascade
from image_analysis.service import timestamp, utc_now

DOCS = Path(__file__).resolve().parents[1] / "docs"
POLICY = DOCS / "screen-qa-v3.json"
DIGEST = "7f12816863911d0266267fc17e98dc2ad0bde57ecdbb44fdbfc6e5a379753b03"


class Probe(MockAdapter):
    async def infer(self, image):
        return GenerationOutput(score=self.value)


class Scores:
    resident = True

    def __init__(self, values):
        self.values = values

    async def __call__(self, name, image):
        value = self.values.get(name, 0.01)
        if isinstance(value, Exception):
            raise value
        return value


@pytest.fixture
def policy(monkeypatch):
    monkeypatch.setenv("DUNDEUNI_RECHECK", "1")
    monkeypatch.setenv("DUNDEUNI_RECHECK_POLICY", str(POLICY))
    monkeypatch.setenv("DUNDEUNI_RECHECK_POLICY_SHA256", DIGEST)
    monkeypatch.setenv("DUNDEUNI_RECHECK_EVALUATION", "1")
    cascade = Cascade.configured(utc_now)
    assert cascade.policy_hash == DIGEST
    return cascade


def analyze(policy, scores, route="SCREEN_CROP", seconds=30):
    settings = Settings(
        mode="CURE_STRIDE",
        probe_cure=True,
        generation_hold_low=0.5,
        generation_hold_high=0.5,
    )
    adapters = {
        "generation": Probe("generation", value=0.1),
        "manipulation": MockAdapter("manipulation", value=0.1),
    }
    adapters["generation"].model_name = "CuRe"
    adapters["manipulation"].model_name = "STRIDE"
    app = create_app(settings, adapters=adapters)
    scorer = Scores(scores)
    app.state.service.cascade.score = scorer
    with TestClient(app, client=("127.0.0.1", 5050)) as client:
        response = client.post(
            ENDPOINT,
            headers=request_headers(),
            files=request_parts(
                fields={
                    "sourceType": route,
                    "deadlineAt": timestamp(utc_now() + timedelta(seconds=seconds)),
                }
            ),
        )
    assert response.status_code == 200
    data = response.json()["recheck"]
    assert data["policyHash"] == policy.policy_hash and data["sourceType"] == route
    return data["axes"]


def test_image_profile_unchanged(policy):
    prior = json.loads((DOCS / "image-recheck-evaluation.json").read_bytes())
    assert policy.profiles["IMAGE"] == prior["IMAGE"]["models"]
    assert Settings().generation_threshold == 0.5
    assert STRIDE_THRESHOLD == 0.9994966983795166


@pytest.mark.parametrize(
    "model,axis,limit",
    [
        ("C21", "generation", 0.31),
        ("TruFor", "manipulation", 0.75),
        ("F203", "manipulation", 0.83),
    ],
)
@pytest.mark.parametrize("delta", [-1e-6, 0, 1e-6])
def test_screen_boundaries(policy, model, axis, limit, delta):
    result = analyze(policy, {model: limit + delta})[axis]
    assert result["finalDecision"] == (WARN if delta >= 0 else CLEAR)[axis]
    assert result["warningModel"] == (model if delta >= 0 else None)
    stages = {s["model"]: s for s in result["stages"]}
    assert stages[model]["threshold"] == limit
    if model == "TruFor" and delta >= 0:
        assert stages["F203"]["status"] == "SKIPPED"


def test_same_scores_use_distinct_profiles(policy):
    values = {"C21": 0.32, "F203": 0.81}
    screen = analyze(policy, values)
    image = analyze(policy, values, "IMAGE")
    assert screen["generation"]["warningModel"] == "C21"
    assert image["generation"]["finalDecision"] == CLEAR["generation"]
    assert screen["manipulation"]["finalDecision"] == CLEAR["manipulation"]
    assert image["manipulation"]["warningModel"] == "F203"


@pytest.mark.parametrize(
    "value,status",
    [
        (asyncio.TimeoutError(), "TIMEOUT"),
        (RuntimeError(), "FAILED"),
        (None, "NO_BUDGET"),
    ],
)
def test_incomplete_screen_check_is_not_clear(policy, value, status):
    axes = analyze(policy, {"F203": value}, seconds=6 if value is None else 30)
    assert axes["manipulation"]["stages"][-1]["status"] == status
    assert axes["manipulation"]["finalDecision"] == "INCONCLUSIVE"
    assert axes["generation"]["finalDecision"] == CLEAR["generation"]


def test_screen_qa_requires_opt_in_and_exact_digest(policy, monkeypatch):
    monkeypatch.delenv("DUNDEUNI_RECHECK_EVALUATION")
    assert not Cascade.configured(utc_now).profiles
    monkeypatch.setenv("DUNDEUNI_RECHECK_EVALUATION", "1")
    monkeypatch.setenv("DUNDEUNI_RECHECK_POLICY_SHA256", "0" * 64)
    assert not Cascade.configured(utc_now).profiles
