from __future__ import annotations

from collections import defaultdict
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent


def auc(labels, scores):
    labels, scores = np.array(labels), np.array(scores)
    positive, negative = scores[labels == 1], scores[labels == 0]
    if not positive.size or not negative.size:
        return None
    return float(
        (
            (positive[:, None] > negative).astype(float)
            + 0.5 * (positive[:, None] == negative)
        ).mean()
    )


def rate_ci(k, n):
    if n == 0:
        return None
    z = 1.959963984540054
    p = k / n
    denominator = 1 + z * z / n
    center = (p + z * z / (2 * n)) / denominator
    radius = z * ((p * (1 - p) / n + z * z / (4 * n * n)) ** 0.5) / denominator
    return [max(0, center - radius), min(1, center + radius)]


def basic(labels, decisions):
    y = np.array(labels)
    decision = np.array(decisions)
    positive = y == 1
    detected = decision == "SUSPECTED"
    clear = decision == "NO_CLEAR_SIGNAL"
    hold = decision == "INCONCLUSIVE"
    tp, fp = int((positive & detected).sum()), int((~positive & detected).sum())
    # Effective FN includes withheld positives: no apparent gain from abstention.
    fn, tn = int((positive & ~detected).sum()), int((~positive & ~detected).sum())
    npos, nneg = int(positive.sum()), int((~positive).sum())
    return {
        "n": len(y),
        "positive": npos,
        "negative": nneg,
        "tp": tp,
        "fp": fp,
        "tn": tn,
        "fn_effective": fn,
        "positive_explicit_no_signal": int((positive & clear).sum()),
        "positive_hold": int((positive & hold).sum()),
        "negative_hold": int((~positive & hold).sum()),
        "fpr": fp / max(1, nneg),
        "fnr_effective": fn / max(1, npos),
        "fnr_explicit_no_signal": int((positive & clear).sum()) / max(1, npos),
        "image_f1": 2 * tp / max(1, 2 * tp + fp + fn),
        "precision": tp / max(1, tp + fp),
        "recall": tp / max(1, npos),
        "hold_rate": float(hold.mean()),
        "balanced_accuracy": ((tp / max(1, npos)) + (tn / max(1, nneg))) / 2,
    }


def group_bootstrap_f1(rows, decisions, repeats=1000):
    [r["label"] for r in rows]
    grouped = defaultdict(lambda: np.zeros(3, dtype=float))
    for row, decision in zip(rows, decisions):
        v = grouped[row["group"]]
        if row["label"] == 1:
            v[0 if decision == "SUSPECTED" else 2] += 1
        elif decision == "SUSPECTED":
            v[1] += 1
    values = np.stack(list(grouped.values()))
    rng = np.random.default_rng(20261103)
    totals = values[rng.integers(0, len(values), size=(repeats, len(values)))].sum(
        axis=1
    )
    f1 = (
        2 * totals[:, 0] / np.maximum(1, 2 * totals[:, 0] + totals[:, 1] + totals[:, 2])
    )
    return np.quantile(f1, [0.025, 0.975]).tolist()


def candidates(task):
    if task == "generation":
        return [
            {"feature": v} for v in ["center", "mean_five", "median_five", "max_five"]
        ]
    return [{"alpha_opensdi": v} for v in [0, 0.25, 0.5, 0.75, 1]]


def score(row, candidate, task):
    if task == "generation":
        return row["features"][candidate["feature"]]
    a = candidate["alpha_opensdi"]
    return a * row["scores"]["opensdi"] + (1 - a) * row["scores"]["sofake"]


def select(development, task):
    # Use development labels only.
    rows = [r for r in development if r["split"] == "development"]
    panels = sorted({(r["dataset"], r["condition"]) for r in rows})
    best = None
    for index, candidate in enumerate(candidates(task)):
        values = np.array([score(r, candidate, task) for r in rows])
        thresholds = sorted(
            {0.0, 1.00000001, *values.tolist(), *np.nextafter(values, np.inf).tolist()}
        )
        index_sets = [
            [i for i, r in enumerate(rows) if (r["dataset"], r["condition"]) == panel]
            for panel in panels
        ]
        for threshold in thresholds:
            measures = []
            for indices in index_sets:
                labels = [rows[i]["label"] for i in indices]
                decisions = [
                    "SUSPECTED" if values[i] >= threshold else "NO_CLEAR_SIGNAL"
                    for i in indices
                ]
                measures.append(basic(labels, decisions))
            violation = max(
                max(
                    0,
                    m["fpr"] - 0.2,
                    m["fnr_effective"] - 0.2,
                    0.8 - m["image_f1"] if task == "generation" else 0,
                )
                for m in measures
            )
            rank = (
                round(violation, 12),
                max(m["fnr_effective"] for m in measures),
                float(np.mean([m["fnr_effective"] for m in measures])),
                float(np.mean([m["fpr"] for m in measures])),
                index,
                threshold,
            )
            if best is None or rank < best[0]:
                best = (
                    rank,
                    {
                        "task": task,
                        **candidate,
                        "threshold": threshold,
                        "rule": (
                            "score >= threshold; binary scree"
                            "ning, no score probability claim"
                        ),
                        "development_feasible": violation <= 1e-10,
                        "development_worst_fpr": max(m["fpr"] for m in measures),
                        "development_worst_fnr_effective": max(
                            m["fnr_effective"] for m in measures
                        ),
                        "development_min_f1": min(m["image_f1"] for m in measures),
                        "selection_uses_comparison_labels": False,
                    },
                )
    return best[1]


def panels(rows, decisions_fn, scores_fn, task, localization_key=None):
    grouped = defaultdict(list)
    for r in rows:
        grouped[(r["split"], r["dataset"], r["condition"])].append(r)
    result = []
    for key, group in sorted(grouped.items()):
        ds = [decisions_fn(r) for r in group]
        m = basic([r["label"] for r in group], ds)
        m.update(
            split=key[0],
            dataset=key[1],
            condition=key[2],
            auc=auc([r["label"] for r in group], [scores_fn(r) for r in group]),
        )
        m["fpr_ci95"] = rate_ci(m["fp"], m["negative"])
        m["fnr_effective_ci95"] = rate_ci(m["fn_effective"], m["positive"])
        m["image_f1_group_bootstrap_ci95"] = group_bootstrap_f1(group, ds)
        loc = []
        for r in group:
            if r["label"] == 1 and r.get("localization"):
                loc.append(
                    r["localization"][localization_key]
                    if localization_key is not None
                    else r["localization"]
                )
        if loc:
            m["localization_all_positive_images"] = {
                k: float(np.mean([x[k] for x in loc]))
                for k in [
                    "pixel_f1",
                    "iou",
                    "pixel_recall",
                    "pixel_precision",
                    "gt_area_fraction",
                ]
            }
            m["localization_n"] = len(loc)
        m["targets_pass"] = (
            m["fpr"] <= 0.2
            and m["fnr_effective"] <= 0.2
            and (task != "generation" or m["image_f1"] >= 0.8)
        )
        result.append(m)
    return result
