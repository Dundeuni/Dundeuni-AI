# Bootstrap local model paths or environment before importing dependencies.
# ruff: noqa: E402
"""Fit spatial feature corrections using fixed splits and development margin targets."""

import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT))
from research.improvement_v1.select_and_report import panels

SPATIAL = HERE.parent / "improvement_v74_spatial_features"
BASE = HERE.parent / "improvement_v71_pair_refinement/frozen.json"


def write(name, payload):
    (HERE / name).write_text(
        json.dumps(payload, indent=2, allow_nan=False), encoding="utf-8"
    )


def fixed_selection(rows, scores, threshold):
    report = panels(
        [{**r, "score": float(s)} for r, s in zip(rows, scores)],
        lambda r: "SUSPECTED" if r["score"] >= threshold else "NO_CLEAR_SIGNAL",
        lambda r: r["score"],
        "manipulation",
    )
    fp = np.array([r["fpr"] for r in report])
    fn = np.array([r["fnr_effective"] for r in report])
    violation = max(0.0, float(fp.max()) - 0.15, float(fn.max()) - 0.15)
    return {
        "threshold": threshold,
        "development_feasible": violation <= 1e-10,
        "development_worst_fpr": float(fp.max()),
        "development_worst_fnr_effective": float(fn.max()),
        "rank": [
            round(violation, 12),
            float(fn.max()),
            float(fn.mean()),
            float(fp.mean()),
        ],
        "fixed_baseline_threshold": True,
        "selection_uses_comparison_labels": False,
    }
