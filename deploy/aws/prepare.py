"""Verify the six handoff archives, then install only runtime assets."""

import argparse
import hashlib
import json
import tempfile
from pathlib import Path, PurePosixPath
from zipfile import ZipFile

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
BLOCK = 4 << 20


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def validate_name(name):
    path = PurePosixPath(name)
    if (
        not path.parts
        or path.is_absolute()
        or ".." in path.parts
        or ":" in name
        or chr(92) in name
        or str(path) != name
    ):
        raise ValueError(f"Invalid archive member: {name}")
    return path


def wanted(name):
    return (
        name.startswith(
            (
                "baseline/",
                "lab/vendor/",
                "lab/IMDLBenCo/",
                "lab/research/",
                "lab/models/",
                "text/ax31/runtime/ax-base/",
            )
        )
        or name == "text/ax31/assets/epoch-31.safetensors"
    )


def unpack(path, destination, seen):
    with ZipFile(path) as archive:
        names = archive.namelist()
        manifests = [
            n for n in names if n.startswith("checksums/") and n.endswith(".sha256")
        ]
        if len(manifests) != 1 or len(names) != len(set(names)):
            raise ValueError(f"Unexpected ZIP layout: {path.name}")
        manifest = manifests[0]
        records = archive.read(manifest).decode("utf-8-sig").splitlines()
        hashes = dict(line.split("  ", 1)[::-1] for line in records)
        if len(hashes) != len(records) or set(hashes) != set(names) - {manifest}:
            raise ValueError(f"Incomplete manifest: {path.name}")
        for name, expected in hashes.items():
            relative = validate_name(name)
            if not wanted(name):
                continue
            if name in seen:
                raise ValueError(f"Duplicate asset: {name}")
            seen.add(name)
            target = destination / relative
            target.parent.mkdir(parents=True, exist_ok=True)
            h = hashlib.sha256()
            with archive.open(name) as src, target.open("xb") as out:
                while block := src.read(BLOCK):
                    h.update(block)
                    out.write(block)
            if h.hexdigest() != expected:
                raise ValueError(f"Checksum mismatch: {name}")


def install(source, destination):
    if destination.exists() or destination.is_symlink():
        raise FileExistsError(f"Use a new destination: {destination}")
    destination.parent.mkdir(parents=True, exist_ok=True)
    seen = set()
    with tempfile.TemporaryDirectory(dir=destination.parent) as tmp:
        stage = Path(tmp) / "assets"
        for line in (HERE / "archives.txt").read_text().splitlines():
            filename, size, expected = line.split()
            path = source / filename
            if filename == "AX31-Text.zip" and not path.exists():
                path = source / "ax31-epoch31.zip"
            if path.stat().st_size != int(size) or digest(path) != expected:
                raise ValueError(f"Unexpected archive: {path.name}")
            unpack(path, stage, seen)
            print("OK", path.name, flush=True)
        ax = json.loads((ROOT / "text-ai/ax31/assets/MODEL_MANIFEST.json").read_bytes())
        for name, entry in ax["base_files"].items():
            if digest(stage / "text/ax31/runtime/ax-base" / name) != entry["sha256"]:
                raise ValueError(f"Unexpected A.X base file: {name}")
        if (
            digest(stage / "text/ax31/assets/epoch-31.safetensors")
            != ax["adapter"]["sha256"]
        ):
            raise ValueError("Unexpected A.X adapter")
        stage.rename(destination)
    print("Installed", len(seen), "files")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("archives", type=Path)
    parser.add_argument("destination", type=Path)
    args = parser.parse_args()
    install(args.archives, args.destination)
