"""Vectorized minimax threshold selection using development labels only."""

import numpy as np


def select_scalar(rows, scores, *, fpr_target=0.2, fnr_target=0.2):
    indices = [i for i, r in enumerate(rows) if r["split"] == "development"]
    if not indices:
        raise ValueError("No development inputs")
    selected = [rows[i] for i in indices]
    values = np.asarray(scores, dtype=float)[indices]
    if not np.isfinite(values).all():
        raise ValueError("Nonfinite scores")
    unique = np.unique(values)
    thresholds = np.r_[0.0, (unique[:-1] + unique[1:]) / 2, 1.00000001]
    detected = values[:, None] >= thresholds[None, :]
    groups = sorted({(r["dataset"], r["condition"]) for r in selected})
    fp = []
    fn = []
    for key in groups:
        negative = [
            i
            for i, r in enumerate(selected)
            if (r["dataset"], r["condition"]) == key and not r["label"]
        ]
        positive = [
            i
            for i, r in enumerate(selected)
            if (r["dataset"], r["condition"]) == key and r["label"]
        ]
        if not negative or not positive:
            raise ValueError("Missing calibration class")
        fp.append(detected[negative].mean(0))
        fn.append((~detected[positive]).mean(0))
    fp = np.stack(fp)
    fn = np.stack(fn)
    violation = np.maximum(
        0, np.maximum(fp.max(0) - fpr_target, fn.max(0) - fnr_target)
    )
    order = np.lexsort(
        (thresholds, fp.mean(0), fn.mean(0), fn.max(0), np.round(violation, 12))
    )
    best = int(order[0])
    rank = [
        round(float(violation[best]), 12),
        float(fn[:, best].max()),
        float(fn[:, best].mean()),
        float(fp[:, best].mean()),
    ]
    return {
        "threshold": float(thresholds[best]),
        "development_feasible": bool(violation[best] <= 1e-10),
        "development_worst_fpr": float(fp[:, best].max()),
        "development_worst_fnr_effective": float(fn[:, best].max()),
        "selection_uses_comparison_labels": False,
        "rank": rank,
        "threshold_rule": "midpoints between unique development scores; >= cutoff",
    }
