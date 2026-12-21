# Bootstrap local model paths or environment before importing dependencies.
# ruff: noqa: E402
"""Fit a linear classifier with an exact paired-view covariance penalty."""

import hashlib
import json
import sys
from collections import Counter
from pathlib import Path

import numpy as np
from scipy.optimize import minimize
from scipy.special import expit, logsumexp

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1]))
from research.scalar_head_selection import select_scalar

SOURCE = HERE.parent / "improvement_v41_so_transfer"
EXTRA = HERE.parent / "improvement_v40_larger_dev"
CONDITIONS = ("original", "jpeg90", "jpeg85")


def write(name, value):
    (HERE / name).write_text(
        json.dumps(value, indent=2, allow_nan=False), encoding="utf-8"
    )


def matrix(root, rows):
    return np.stack(
        [np.load(root / r["features"], allow_pickle=False) for r in rows]
    ).astype(np.float64)


def main(
    normal_only=False,
    source=SOURCE,
    output_prefix=None,
    robust_eta=0.0,
    added_weight=1.0,
    sparse_weight=0.0,
    edit_pair_weight=0.0,
    operating_weight=0.0,
    maskclip_dir=None,
):
    prefix = (
        output_prefix
        if output_prefix is not None
        else ("normal_" if normal_only else "")
    )
    paths = [root / "feature_manifest.json" for root in (source, EXTRA)]
    rows, extra = [json.loads(path.read_bytes()) for path in paths]
    train = [r for r in rows if r["split"] == "training"]
    dev = [r for r in rows if r["split"] == "development"]
    assert (
        len(train)
        == json.loads((source / "protocol.json").read_bytes())["train_images"] * 3
        and len(dev) + len(extra) == 1500
    )
    assert not {r["group"] for r in train} & {r["group"] for r in dev + extra}
    auxiliary = {}
    auxiliary_sha = None
    if maskclip_dir is not None:
        feature_path = maskclip_dir / "features.jsonl"
        raw = feature_path.read_bytes()
        auxiliary_sha = hashlib.sha256(raw).hexdigest()
        receipt = json.loads((maskclip_dir / "features_verified.json").read_bytes())
        assert receipt == {"count": 6300, "sha256": auxiliary_sha}
        auxiliary = {
            (r["id"], r["condition"]): r for r in map(json.loads, raw.splitlines())
        }
        assert len(auxiliary) == len(rows + extra) == 6300

    def features(root, records):
        base = matrix(root, records)
        if not auxiliary:
            return base
        vectors = []
        for row in records:
            record = auxiliary[row["id"], row["condition"]]
            assert all(
                row[k] == record[k] for k in ("dataset", "group", "label", "split")
            )
            vectors.append(record["features"])
        combined = np.column_stack((base, np.asarray(vectors, dtype=np.float64)))
        assert combined.shape == (len(records), 1030) and np.isfinite(combined).all()
        return combined

    write(
        prefix + "protocol.json",
        {
            "feature_manifest_sha256": [
                hashlib.sha256(p.read_bytes()).hexdigest() for p in paths
            ],
            "source_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
            "l2": [0.01, 0.1],
            "paired_penalties": [0.0, 0.1, 1.0, 10.0],
            "selection": "development500 only, one cutoff",
            "normal_only": normal_only,
            "robust_eta": robust_eta,
            "added_weight": added_weight,
            "sparse_weight": sparse_weight,
            "edit_pair_weight": edit_pair_weight,
            "operating_weight": operating_weight,
            "maskclip_features_sha256": auxiliary_sha,
        },
    )
    x = features(source, train)
    dx = np.concatenate((features(source, dev), features(EXTRA, extra)))
    mean, std = x.mean(0), np.maximum(x.std(0), 1e-6)
    x, dx = (x - mean) / std, (dx - mean) / std
    counts = Counter((r["dataset"], r["label"]) for r in train)
    weights = np.array([1 / counts[r["dataset"], r["label"]] for r in train])
    if added_weight != 1:
        baseline_path = SOURCE / "manifest.json"
        baseline_ids = {r["id"] for r in json.loads(baseline_path.read_bytes())}
        additional = np.array([r["id"] not in baseline_ids for r in train])
        assert additional.sum() == 240
        weights[additional] *= added_weight
    weights /= weights.sum()
    labels = np.array([r["label"] for r in train])
    if robust_eta or operating_weight:
        group_keys = [(r["dataset"], r["label"], r["condition"]) for r in train]
        group_lookup = {key: i for i, key in enumerate(sorted(set(group_keys)))}
        group_ids = np.array([group_lookup[key] for key in group_keys])
        group_sizes = np.bincount(group_ids)
    lookup = {(r["id"], r["condition"]): i for i, r in enumerate(train)}
    parents = [r for r in train if r["condition"] == "original"]
    indices = np.array([[lookup[r["id"], c] for c in CONDITIONS] for r in parents])
    if normal_only:
        indices = indices[[r["label"] == 0 for r in parents]]
    differences = (x[indices[:, 1:]] - x[indices[:, :1]]).reshape(-1, x.shape[1])
    pair_weights = np.repeat(weights[indices[:, 0]], 2)
    pair_weights /= pair_weights.sum()
    covariance = differences.T @ (differences * pair_weights[:, None])
    if edit_pair_weight:
        paired_rows = {}
        for index, row in enumerate(train):
            paired_rows.setdefault((row["group"], row["condition"]), {})[
                row["label"]
            ] = index
        edit_pairs = [pair for pair in paired_rows.values() if set(pair) == {0, 1}]
        assert len(edit_pairs) == 173 * 3
        edit_deltas = x[[p[1] for p in edit_pairs]] - x[[p[0] for p in edit_pairs]]
    candidates = []
    for l2 in (0.01, 0.1):
        for paired in (0.0, 0.1, 1.0, 10.0):
            penalty = l2 * np.eye(x.shape[1]) + paired * covariance

            def objective(theta, penalty=penalty):
                z = x @ theta[:-1] + theta[-1]
                gradient = penalty @ theta[:-1]
                point_loss = np.logaddexp(0, z) - labels * z
                effective = weights
                loss = weights @ point_loss
                if robust_eta:
                    group_loss = (
                        np.bincount(group_ids, weights=point_loss) / group_sizes
                    )
                    scaled = robust_eta * group_loss
                    normalizer = logsumexp(scaled)
                    mixture = np.exp(scaled - normalizer)
                    effective = 0.5 * (
                        weights + mixture[group_ids] / group_sizes[group_ids]
                    )
                    loss = 0.5 * (
                        loss + (normalizer - np.log(len(group_sizes))) / robust_eta
                    )
                err = effective * (expit(z) - labels)
                if operating_weight:
                    sign = 1 - 2 * labels
                    soft_error = expit(2 * sign * z)
                    rates = np.bincount(group_ids, weights=soft_error) / group_sizes
                    excess = np.maximum(rates - 0.2, 0)
                    loss += operating_weight * np.mean(excess**2)
                    err += (
                        operating_weight
                        * 4
                        * excess[group_ids]
                        * soft_error
                        * (1 - soft_error)
                        * sign
                        / (group_sizes[group_ids] * len(group_sizes))
                    )
                loss = loss + 0.5 * theta[:-1] @ gradient
                if sparse_weight:
                    smooth_abs = np.hypot(theta[:-1], 0.001)
                    loss += sparse_weight * np.sum(smooth_abs - 0.001)
                    gradient += sparse_weight * theta[:-1] / smooth_abs
                if edit_pair_weight:
                    margins = edit_deltas @ theta[:-1]
                    loss += edit_pair_weight * np.logaddexp(0, -margins).mean()
                    gradient -= (
                        edit_pair_weight
                        * (edit_deltas.T @ expit(-margins))
                        / len(margins)
                    )
                return float(loss), np.r_[x.T @ err + gradient, err.sum()]

            fit = minimize(
                objective,
                np.zeros(x.shape[1] + 1),
                jac=True,
                method="L-BFGS-B",
                options={"maxiter": 3000, "ftol": 1e-11, "gtol": 1e-7},
            )
            assert fit.success, fit.message
            values = expit(dx @ fit.x[:-1] + fit.x[-1])
            selection = select_scalar(dev + extra, values)
            candidates.append(
                {
                    "l2": l2,
                    "paired": paired,
                    "selection": selection,
                    "theta": fit.x.tolist(),
                }
            )
    winners = {
        key: min(
            (r for r in candidates if bool(r["paired"]) == active),
            key=lambda r: r["selection"]["rank"],
        )
        for key, active in [("control", False), ("paired", True)]
    }
    write(
        prefix + "frozen.json",
        {
            "models": winners,
            "mean": mean.tolist(),
            "std": std.tolist(),
            "candidates": [
                {k: v for k, v in r.items() if k != "theta"} for r in candidates
            ],
        },
    )


if __name__ == "__main__":
    main(
        source=HERE.parent / "improvement_v45_targeted_data",
        output_prefix="maskclip_",
        added_weight=0.5,
        maskclip_dir=HERE.parent / "improvement_v56_maskclip",
    )
