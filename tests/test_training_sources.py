"""Check submission sources without accessing private files or loading models."""

import ast
import json
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
TRAIN = ROOT / "training"
INDEX = json.loads((TRAIN / "sources.json").read_bytes())


def test_release_identifiers():
    models = json.loads((ROOT / "recheck_runtime/models.json").read_bytes())
    ax = json.loads((ROOT / "text-ai/ax31/assets/MODEL_MANIFEST.json").read_bytes())
    artifacts = INDEX["artifacts"]
    assert set(artifacts) == {"C21", "F203", "PROBE-CuRe", "STRIDE", "A.X"}
    for key, task in (("C21", "generation"), ("F203", "manipulation")):
        assert artifacts[key]["sha256"] == models[task]["head_sha256"]
    for key, name, constant in (
        ("PROBE-CuRe", "cure", "PROBE_SHA256"),
        ("STRIDE", "stride_adapter", "HEAD_SHA"),
    ):
        code = (ROOT / f"src/image_analysis/{name}.py").read_text("utf8")
        assert re.search(
            rf'^{constant}\s*=\s*["\x27]{artifacts[key]["sha256"]}["\x27]', code, re.M
        )
    assert all(
        ax["adapter"][field] == value for field, value in artifacts["A.X"].items()
    )
    assert INDEX["ax31"]["base_revision"] == ax["base_revision"]
    assert (
        artifacts["A.X"]["file"]
        == f"epoch-{INDEX['ax31']['selected_epoch']}.safetensors"
    )


def test_training_sources():
    paths = {TRAIN / p for p in INDEX["original_sha256"]}
    scripts = {
        TRAIN / "probe_cure/research/cure_probe_sd21_2048/initialize.py",
        TRAIN / "forensics_lab/research/improvement_v57_exposed_diagnostic/prepare.py",
    }
    for path, digest in INDEX["original_sha256"].items():
        assert re.fullmatch("[0-9a-f]{64}", digest)
        assert (TRAIN / path).resolve().is_relative_to(TRAIN.resolve())
        assert (TRAIN / path).is_file()
    for p in paths | scripts:
        if p.suffix == ".py":
            ast.parse(p.read_text("utf8"), filename=str(p))
    for rel in (
        "probe_cure/research/cure_probe_sd21_2048/detector.py",
        "stride/stride_train.py",
        "forensics_lab/research/improvement_v3_generation/train.py",
        "forensics_lab/research/improvement_v80_context_residual/train.py",
    ):
        assert TRAIN / rel in paths


def test_training_metadata_scope():
    protocol = json.loads((TRAIN / "probe_cure/protocol.json").read_bytes())
    assert set(protocol) == {"experiment", "seed", "generator", "detector"}
    assert (
        protocol["generator"]["images"]
        == protocol["generator"]["reused_images"]
        + protocol["generator"]["additional_images"]
    )
    assert set(INDEX) == {"artifacts", "original_sha256", "ax31"}
    keys = {
        "results",
        "evaluation",
        "scores",
        "selected_validation",
        "history",
        "metrics",
    }

    def check(node):
        if isinstance(node, dict):
            assert not keys.intersection(node)
            for value in node.values():
                check(value)
        elif isinstance(node, list):
            for value in node:
                check(value)

    check(protocol)
    check(INDEX)
