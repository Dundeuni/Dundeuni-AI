"""Initialize a new 2,048-image run from the 512-image generator state."""

import shutil
from pathlib import Path

import torch
from common import RUN_DIR, P, read, sha


def main():
    previous = P / "runs/20261018_cure_probe_sd21_512"
    checkpoint = previous / "generator_resume.pt"
    if (
        not read(RUN_DIR / "data_ready.json")["passed"]
        or read(previous / "generator_complete.json")["generated"] != 512
    ):
        raise ValueError("Check data preparation and the 512-image run")
    if (
        torch.load(checkpoint, map_location="cpu", weights_only=True)["completed"]
        != 512
    ):
        raise ValueError("Expected 512 completed generator samples")
    protocol = Path(__file__).resolve().parents[2] / "protocol.json"
    if read(protocol)["generator"]["resume_completed"] != 512:
        raise ValueError("Unexpected generator protocol")
    for src in (protocol, checkpoint):
        if (RUN_DIR / src.name).exists():
            raise FileExistsError(
                f"Already initialized or incomplete run: {RUN_DIR / src.name}"
            )
    for src in (protocol, checkpoint):
        with src.open("rb") as source, (RUN_DIR / src.name).open("xb") as target:
            shutil.copyfileobj(source, target)
        if sha(src) != sha(RUN_DIR / src.name):
            raise OSError(f"Copy failed: {src.name}")


if __name__ == "__main__":
    main()
