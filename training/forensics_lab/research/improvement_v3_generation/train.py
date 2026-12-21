# Bootstrap local model paths or environment before importing dependencies.
# ruff: noqa: E402
"""Fit on disjoint training images; select only on calibration, freeze the head."""

import json
import sys
from pathlib import Path

import numpy as np
from scipy.optimize import minimize
from scipy.special import expit

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1]))
from research.improvement_v1.select_and_report import panels, select


def fit(x, y, weight, l2):
    def objective(theta):
        z = x @ theta[:-1] + theta[-1]
        loss = np.dot(weight, np.logaddexp(0, z) - y * z) + 0.5 * l2 * np.dot(
            theta[:-1], theta[:-1]
        )
        error = weight * (expit(z) - y)
        return loss, np.r_[x.T @ error + l2 * theta[:-1], error.sum()]

    result = minimize(
        objective,
        np.zeros(x.shape[1] + 1),
        jac=True,
        method="L-BFGS-B",
        options={"maxiter": 2000, "gtol": 1e-8, "ftol": 1e-12},
    )
    if not result.success:
        raise RuntimeError(result.message)
    return result.x, {
        "iterations": result.nit,
        "loss": float(result.fun),
        "converged": True,
    }


def main():
    protocol = json.loads((HERE / "protocol.json").read_text(encoding="utf-8"))
    verified = json.loads((HERE / "extraction_verification.json").read_text())
    assert (
        verified["complete"]
        and verified["manifest_sha256"] == protocol["manifest_sha256"]
    )
    rows = json.loads((HERE / "feature_manifest.json").read_text(encoding="utf-8"))
    train = [r for r in rows if r["split"] == "training"]
    calibration = [r for r in rows if r["split"] == "development"]
    assert len(train) == 4800 and len(calibration) == 360
    assert not {r["group"] for r in train} & {
        r["group"] for r in rows if r["split"] != "training"
    }
    x = np.stack(
        [np.load(HERE / r["features"], allow_pickle=False) for r in train]
    ).astype("float64")
    assert x.shape == (4800, 384) and np.isfinite(x).all()
    mean = x.mean(0)
    std = np.maximum(x.std(0), 1e-6)
    x = (x - mean) / std
    y = np.array([r["label"] for r in train], dtype=float)
    # Equal dataset/class mass, equal conditions within each selected image.
    counts = {
        key: sum((r["dataset"], r["label"]) == key for r in train)
        for key in {(r["dataset"], r["label"]) for r in train}
    }
    weights = np.array(
        [1 / (len(counts) * counts[r["dataset"], r["label"]]) for r in train]
    )
    cx = (
        np.stack(
            [np.load(HERE / r["features"], allow_pickle=False) for r in calibration]
        )
        - mean
    ) / std
    candidates = []
    fitted = []
    for index, l2 in enumerate(protocol["l2_candidates"]):
        theta, optimization = fit(x, y, weights, l2)
        scores = expit(cx @ theta[:-1] + theta[-1])
        scored = [
            {
                **r,
                "features": {
                    k: float(s)
                    for k in ["center", "mean_five", "median_five", "max_five"]
                },
            }
            for r, s in zip(calibration, scores)
        ]
        selection = select(scored, "generation")
        metrics = panels(
            scored,
            lambda r, selection=selection: "SUSPECTED"
            if r["features"]["center"] >= selection["threshold"]
            else "NO_CLEAR_SIGNAL",
            lambda r: r["features"]["center"],
            "generation",
        )
        violation = max(
            max(0, p["fpr"] - 0.2, p["fnr_effective"] - 0.2, 0.8 - p["image_f1"])
            for p in metrics
        )
        rank = (
            round(violation, 12),
            max(p["fnr_effective"] for p in metrics),
            float(np.mean([p["fnr_effective"] for p in metrics])),
            float(np.mean([p["fpr"] for p in metrics])),
            index,
        )
        candidates.append(
            {
                "l2": l2,
                "selection": selection,
                "optimization": optimization,
                "rank": rank,
            }
        )
        fitted.append(theta)
        print(json.dumps(candidates[-1]), flush=True)
    index = min(range(len(candidates)), key=lambda i: candidates[i]["rank"])
    winner = candidates[index]
    theta = fitted[index]
    frozen = {
        "architecture": "384 frozen CF features + linear binary classifier",
        "parameters": 385,
        "train_images": 1200,
        "calibration_images": 120,
        "manifest_sha256": protocol["manifest_sha256"],
        "l2": winner["l2"],
        "threshold": winner["selection"]["threshold"],
        "selection": winner["selection"],
        "mean": mean.tolist(),
        "std": std.tolist(),
        "theta": theta.tolist(),
        "selection_uses_comparison_labels": False,
        "candidates": candidates,
    }
    target = HERE / "frozen_head.json"
    if target.exists():
        assert json.loads(target.read_text()) == json.loads(json.dumps(frozen))
    else:
        target.write_text(json.dumps(frozen, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
