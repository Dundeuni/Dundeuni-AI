"""Checks for the standalone C21/F203 worker, without private model files."""

import json
import os
import shutil
from pathlib import Path

import pytest

from image_analysis import recheck_worker as worker
from image_analysis.recheck import recheck_python


def test_manifest_covers_runtime():
    root = worker.BUNDLED
    manifest = root / "sha256.json"
    worker.verify(manifest, worker.MANIFEST_SHA256)
    entries = json.loads(manifest.read_bytes())
    assert set(entries) == {p.name for p in root.glob("*.py")} | {"models.json"}
    for filename, digest in entries.items():
        worker.verify(root / filename, digest)


@pytest.mark.parametrize(
    "filename", ["context_partial.py", "models.json", "sha256.json"]
)
def test_reject_modified_runtime(monkeypatch, tmp_path, filename):
    runtime = tmp_path / "recheck_runtime"
    shutil.copytree(worker.BUNDLED, runtime)
    monkeypatch.setattr(worker, "BUNDLED", runtime)
    (runtime / filename).write_bytes(b"changed")
    with pytest.raises(ValueError, match="Unrecognized"):
        worker.load_bundled(tmp_path, "F203", "cpu")


@pytest.mark.parametrize("name,kind", [("C21", "generation"), ("F203", "manipulation")])
def test_missing_and_corrupt_heads(monkeypatch, tmp_path, name, kind):
    monkeypatch.setenv("DUNDEUNI_RECHECK_ASSETS", str(tmp_path))
    entry = json.loads((worker.BUNDLED / "models.json").read_bytes())[kind]
    head = tmp_path / entry["head_path"]
    with pytest.raises(FileNotFoundError):
        worker.load_detector(tmp_path, name, "cpu")
    head.parent.mkdir(parents=True)
    head.write_bytes(b"changed")
    with pytest.raises(ValueError, match="Unrecognized"):
        worker.load_detector(tmp_path, name, "cpu")


def test_worker_python(monkeypatch, tmp_path):
    monkeypatch.delenv("DUNDEUNI_RECHECK_PYTHON", raising=False)
    expected = "Scripts/python.exe" if os.name == "nt" else "bin/python"
    assert recheck_python(tmp_path) == tmp_path / ".venv" / expected
    python = Path("worker-env") / "python"
    monkeypatch.setenv("DUNDEUNI_RECHECK_PYTHON", str(python))
    assert recheck_python(tmp_path) == python.absolute()
