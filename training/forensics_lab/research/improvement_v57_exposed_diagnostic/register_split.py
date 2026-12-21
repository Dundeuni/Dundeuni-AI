"""Seal the diagnostic split before using its feature vectors for model fitting."""

import hashlib
import json
from collections import Counter, defaultdict
from pathlib import Path

HERE = Path(__file__).resolve().parent
SOURCE = HERE.parent / "fresh_partial/manifest.json"
REPORT = HERE.parent / "improvement_v56_maskclip/fresh_verification.json"
SEED = "dundeuni-diagnostic-adaptation-v1"


def sha(raw):
    return hashlib.sha256(raw).hexdigest()


def main():
    raw = SOURCE.read_bytes()
    rows = json.loads(raw)
    assert json.loads(REPORT.read_bytes())["manifest_sha256"] == sha(raw)
    assert len(rows) == len({r["group"] for r in rows}) == 800
    groups = defaultdict(list)
    for row in rows:
        groups[row["dataset"], row["label"]].append(row)
    assert set(groups) == {
        (d, y) for d in ("OpenSDID", "So-Fake-OOD-v3") for y in (0, 1)
    }
    partitions = []
    for _key, group in sorted(groups.items()):
        assert len(group) == 200
        ordered = sorted(group, key=lambda r: sha(f"{SEED}:{r['group']}".encode()))
        for index, row in enumerate(ordered):
            partitions.append(
                {
                    "id": row["id"],
                    "group": row["group"],
                    "dataset": row["dataset"],
                    "label": row["label"],
                    "source_platform": row.get("source_platform"),
                    "role": "adaptation_train"
                    if index < 120
                    else "adaptation_development",
                }
            )
    counts = Counter((r["role"], r["dataset"], r["label"]) for r in partitions)
    output = {
        "source_sha256": sha(raw),
        "seed": SEED,
        "rows": partitions,
        "counts": {"|".join(map(str, k)): v for k, v in counts.items()},
        "scope": "exposed historical cohort; no independent performance claims",
        "assignment_uses_scores": False,
    }
    path = HERE / "split_lock.json"
    if path.exists():
        assert json.loads(path.read_bytes()) == output
    else:
        path.write_text(json.dumps(output, indent=2), encoding="utf-8")
    print(output["counts"])


if __name__ == "__main__":
    main()
