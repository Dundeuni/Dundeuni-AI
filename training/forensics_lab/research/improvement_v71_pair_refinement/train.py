# Bootstrap local model paths or environment before importing dependencies.
# ruff: noqa: E402
"""Development-selected linear corrections from frozen MaskCLIP embeddings."""

import json
import sys
from pathlib import Path

import numpy as np
import torch
from scipy.optimize import minimize
from scipy.special import expit

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT.parents[1]))
from research.improvement_v57_exposed_diagnostic.adapt import (
    EXTRA,
    HIST,
    MASKCLIP,
    balanced,
    combine,
    load_features,
    read,
    sha,
)
from research.scalar_head_selection import select_scalar

from recheck_runtime.combined_partial import CombinedPartialDetector

RESEARCH = HERE.parent
EMBED = RESEARCH / "improvement_v65_maskclip_embeddings"
DIAG = RESEARCH / "improvement_v57_exposed_diagnostic"
EXPAND = RESEARCH / "improvement_v60_transfer_expansion"
BASE = RESEARCH / "improvement_v61_residual_adapter/frozen.json"


def write(name, value):
    (HERE / name).write_text(
        json.dumps(value, indent=2, allow_nan=False), encoding="utf-8"
    )


def main():
    torch.set_num_threads(4)
    launch = read(HERE / "prelaunch_lock.json")
    assert launch["training_script_sha256"] == sha(Path(__file__))
    assert launch["base_head_sha256"] == sha(BASE)
    assert launch["embedding_protocol_sha256"] == sha(EMBED / "protocol.json")
    receipt = read(EMBED / "verification.json")
    assert receipt["complete"] and receipt["inputs"] == 9900
    assert receipt["features_sha256"] == sha(EMBED / "features.jsonl")
    assert receipt["protocol_sha256"] == sha(EMBED / "protocol.json")
    embeddings = [
        json.loads(line)
        for line in (EMBED / "features.jsonl").read_bytes().splitlines()
    ]
    lookup = {(r["id"], r["condition"]): r for r in embeddings}
    assert len(lookup) == len(embeddings) == 9900
    original = read(HIST / "feature_manifest.json")
    extra = read(EXTRA / "feature_manifest.json")
    prior = read(DIAG / "feature_manifest.json")
    role = {r["id"]: r["role"] for r in read(DIAG / "split_lock.json")["rows"]}
    expanded = [
        json.loads(line)
        for line in (EXPAND / "features.jsonl").read_bytes().splitlines()
    ]
    assert (
        sha(EXPAND / "features.jsonl")
        == read(EXPAND / "verification.json")["features_sha256"]
    )
    ht = [r for r in original if r["split"] == "training"]
    hd = [r for r in original if r["split"] == "development"]
    at = [r for r in prior if role[r["id"]] == "adaptation_train"]
    ad = [r for r in prior if role[r["id"]] == "adaptation_development"]
    et = [r for r in expanded if r["adaptation_role"] == "adaptation_train"]
    ed = [r for r in expanded if r["adaptation_role"] == "adaptation_development"]
    comp = [r for r in original if r["split"] == "comparison"]
    train = ht + at + et
    dev = hd + extra + [{**r, "split": "development"} for r in ad + ed]
    assert (len(train), len(dev), len(comp)) == (6480, 2820, 600)
    assert not {r["group"] for r in train} & {r["group"] for r in dev + comp}
    assert not {r["group"] for r in dev} & {r["group"] for r in comp}
    exposed = read(RESEARCH / "fresh_partial_v5/manifest.json")
    assert not {r["group"] for r in train + dev + comp} & {r["group"] for r in exposed}
    protocol = {
        "prelaunch_lock_sha256": sha(HERE / "prelaunch_lock.json"),
        "base_head_sha256": sha(BASE),
        "embedding_protocol_sha256": sha(EMBED / "protocol.json"),
        "embedding_features_sha256": receipt["features_sha256"],
        "split_sha256": sha(DIAG / "split_lock.json"),
        "expansion_sha256": sha(EXPAND / "manifest.json"),
        "training_images": 2160,
        "development_images": 940,
        "architecture": "frozen v61 logit plus linear embedding correction",
        "blocks": {"aggregator": [0, 768]},
        "l2": [0.1],
        "paired_penalties": [0.25, 0.5, 0.75, 1.0, 1.5, 2.0],
        "normalization": "mean/std fitted on training only",
        "candidate_selection": (
            "development minimax rank including froze"
            "n baseline control; one common threshold"
        ),
        "historical_comparison_not_for_selection": True,
        "v5_used_for_fitting_or_selection": False,
    }
    protocol_path = HERE / "protocol.json"
    if protocol_path.exists():
        assert read(protocol_path) == protocol, "Training protocol changed"
    else:
        write("protocol.json", protocol)
    old_aux, new_aux = load_features(MASKCLIP), load_features(DIAG)
    base_train = np.concatenate(
        (
            combine(HIST, ht, old_aux),
            combine(DIAG, at, new_aux),
            np.array([r["features"] for r in et]),
        )
    )
    base_dev = np.concatenate(
        (
            combine(HIST, hd, old_aux),
            combine(EXTRA, extra, old_aux),
            combine(DIAG, ad, new_aux),
            np.array([r["features"] for r in ed]),
        )
    )
    base_comp = combine(HIST, comp, old_aux)
    base = CombinedPartialDetector.__new__(CombinedPartialDetector)
    base.initialize_head(read(BASE))
    offsets = [
        np.array([base.score_features(v)[0] for v in matrix])
        for matrix in (base_train, base_dev, base_comp)
    ]

    def load(rows):
        values = []
        for row in rows:
            r = lookup[row["id"], row["condition"]]
            assert all(r[k] == row[k] for k in ("dataset", "label", "group"))
            path = EMBED / r["features"]
            assert sha(path) == r["features_sha256"]
            vector = np.load(path, allow_pickle=False)
            assert vector.shape == (1536,) and np.isfinite(vector).all()
            values.append(vector)
        return np.asarray(values, dtype=np.float64)

    raw = [load(rows) for rows in (train, dev, comp)]
    mean = raw[0].mean(0)
    std = np.maximum(raw[0].std(0), 1e-6)
    matrices = [(matrix - mean) / std for matrix in raw]
    weights = np.r_[balanced(ht) * 0.75, balanced(at + et) * 0.25]
    assert abs(weights.sum() - 1) < 1e-12
    labels = np.array([r["label"] for r in train])
    index = {(r["id"], r["condition"]): i for i, r in enumerate(train)}
    pairs = [
        (index[r["id"], "original"], index[r["id"], c])
        for r in train
        if r["condition"] == "original"
        for c in ("jpeg90", "jpeg85")
    ]
    assert len(pairs) == 4320
    a, b = np.array(pairs).T
    pw = weights[a]
    pw = pw / pw.sum()
    base_difference = offsets[0][b] - offsets[0][a]
    candidates = [
        {
            "block": "baseline",
            "l2": None,
            "selection": select_scalar(dev, expit(offsets[1])),
        }
    ]
    parameters = [None]
    for block, (start, end) in protocol["blocks"].items():
        x, dx, cx = [np.c_[v[:, start:end], np.ones(len(v))] for v in matrices]
        difference = x[b] - x[a]
        for paired in protocol["paired_penalties"]:
            l2 = 0.1

            def objective(theta, x=x, difference=difference, paired=paired, l2=l2):
                z = offsets[0] + x @ theta
                delta = base_difference + difference @ theta
                regular = theta.copy()
                regular[-1] = 0
                loss = (
                    weights @ (np.logaddexp(0, z) - labels * z)
                    + 0.5 * l2 * (regular @ regular)
                    + 0.5 * paired * (pw @ (delta * delta))
                )
                gradient = (
                    x.T @ (weights * (expit(z) - labels))
                    + l2 * regular
                    + paired * difference.T @ (pw * delta)
                )
                assert np.isfinite(loss) and np.isfinite(gradient).all()
                return float(loss), gradient

            fit = minimize(
                objective,
                np.zeros(x.shape[1]),
                jac=True,
                method="L-BFGS-B",
                options={"maxiter": 500, "gtol": 1e-7, "ftol": 1e-11},
            )
            assert fit.success, fit.message
            selection = select_scalar(dev, expit(offsets[1] + dx @ fit.x))
            candidate = {
                "block": block,
                "l2": l2,
                "paired": paired,
                "selection": selection,
                "iterations": fit.nit,
                "objective": float(fit.fun),
            }
            candidates.append(candidate)
            parameters.append(fit.x)
            print(json.dumps(candidate), flush=True)
    winner = min(
        range(len(candidates)), key=lambda i: candidates[i]["selection"]["rank"]
    )
    selected = candidates[winner]
    theta = parameters[winner]
    write(
        "frozen.json",
        {
            "head_type": "embedding_linear_correction",
            "base_head_path": str(BASE.relative_to(ROOT)),
            "base_head_sha256": sha(BASE),
            "mean": mean.tolist(),
            "std": std.tolist(),
            "winner": selected,
            "candidates": candidates,
            "theta": None if theta is None else theta.tolist(),
            "block_slice": None
            if theta is None
            else protocol["blocks"][selected["block"]],
        },
    )


if __name__ == "__main__":
    main()
