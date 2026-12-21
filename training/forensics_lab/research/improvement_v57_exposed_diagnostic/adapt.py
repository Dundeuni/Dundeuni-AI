"""Adapt the frozen FUSED+MaskCLIP decision using the exposed cohort split."""

import hashlib
import json
import sys
from collections import Counter
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1]))

RESEARCH = HERE.parent
HIST = RESEARCH / "improvement_v45_targeted_data"
EXTRA = RESEARCH / "improvement_v40_larger_dev"
MASKCLIP = RESEARCH / "improvement_v56_maskclip"
HEAD = RESEARCH / "improvement_v53_paired_linear/maskclip_frozen.json"


def read(path):
    return json.loads(path.read_bytes())


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write(name, payload):
    (HERE / name).write_text(
        json.dumps(payload, indent=2, allow_nan=False), encoding="utf-8"
    )


def load_features(folder):
    path = folder / "features.jsonl"
    receipt = read(folder / "features_verified.json")
    assert receipt["sha256"] == sha(path)
    rows = [json.loads(line) for line in path.read_bytes().splitlines()]
    lookup = {(r["id"], r["condition"]): r for r in rows}
    assert len(lookup) == len(rows) == receipt["count"]
    return lookup


def combine(folder, rows, aux):
    features = []
    for row in rows:
        record = aux[row["id"], row["condition"]]
        assert all(record[k] == row[k] for k in ("dataset", "group", "label", "split"))
        base = np.load(folder / row["features"], allow_pickle=False)
        features.append(np.r_[base.astype(np.float64), record["features"]])
    result = np.stack(features)
    assert result.shape == (len(rows), 1030) and np.isfinite(result).all()
    return result


def balanced(rows):
    counts = Counter((r["dataset"], r["label"], r["condition"]) for r in rows)
    weight = np.array(
        [1 / counts[r["dataset"], r["label"], r["condition"]] for r in rows]
    )
    return weight / weight.sum()
