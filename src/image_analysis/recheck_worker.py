"""Isolated local-only scoring with the lab's frozen classifiers."""

import hashlib
import importlib
import json
import sys
from pathlib import Path
from typing import Any


def verify(path: Path, expected: str) -> None:
    if hashlib.sha256(path.read_bytes()).hexdigest() != expected:
        raise ValueError("Unrecognized recheck artifact")


def load_detector(root: Path, name: str, device: str) -> Any:
    release = root / "models/supervised_release.json"
    verify(release, "80de378cd35f72c7c700fed7f20d9230afa4f597fe92d23bd01710df266f869f")
    manifest = json.loads(release.read_bytes())
    sys.path.insert(0, str(root))
    if name == "C21":
        entry = manifest["generation"]
        verify(
            root / "forensics/learned_generation.py",
            "57a61bbcd15d7b960481c602e7fd97a1d85b1d055d8278fa26521b4440d70db1",
        )
        verify(
            root / "forensics/detectors.py",
            "bc1198cee0b8f41f5dc8e2ef24fed0f5233cdcc0692ae7fc19cfd79f4c177a53",
        )
        Detector = importlib.import_module(
            "forensics.learned_generation"
        ).LearnedGenerationDetector
    elif name == "F203":
        entry = manifest["manipulation"]
        for path, digest in entry["runtime_sources"].items():
            verify(root / path, digest)
        verify(root / entry["base_head_path"], entry["base_head_sha256"])
        Detector = importlib.import_module(
            "forensics.context_partial"
        ).ContextPartialDetector
    else:
        raise ValueError("Unknown stage")
    detector = Detector(device, root / entry["head_path"], entry["head_sha256"])
    if detector.threshold != entry["threshold"]:
        raise ValueError("Threshold binding mismatch")
    return detector


if __name__ == "__main__":
    from PIL import Image

    root, name, source, target = sys.argv[1:]
    detector = load_detector(Path(root), name, "cpu")
    with Image.open(source) as source_image, source_image.convert("RGB") as image:
        result = (
            detector.predict(image)
            if name == "C21"
            else detector.predict(image, return_maps=False)
        )
    Path(target).write_text(
        json.dumps(result["score"], allow_nan=False), encoding="ascii"
    )
