# Bootstrap local model paths or environment before importing dependencies.
# ruff: noqa: E402
"""Fit a small residual correction on the fixed combined forensic representation."""

import json
import sys
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1]))
from research.improvement_v57_exposed_diagnostic.adapt import (
    EXTRA,
    HEAD,
    HIST,
    MASKCLIP,
    balanced,
    combine,
    load_features,
    read,
    sha,
)
from research.scalar_head_selection import select_scalar

DIAG = HERE.parent / "improvement_v57_exposed_diagnostic"
EXPAND = HERE.parent / "improvement_v60_transfer_expansion"


def write(name, value):
    (HERE / name).write_text(
        json.dumps(value, indent=2, allow_nan=False), encoding="utf-8"
    )


def main():
    torch.set_num_threads(4)
    torch.manual_seed(20261104)
    fitted = read(HEAD)
    theta = np.asarray(fitted["models"]["paired"]["theta"])
    mean, std = np.asarray(fitted["mean"]), np.asarray(fitted["std"])
    historical = read(HIST / "feature_manifest.json")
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
    ht = [r for r in historical if r["split"] == "training"]
    hd = [r for r in historical if r["split"] == "development"]
    at = [r for r in prior if role[r["id"]] == "adaptation_train"]
    ad = [r for r in prior if role[r["id"]] == "adaptation_development"]
    et = [r for r in expanded if r["adaptation_role"] == "adaptation_train"]
    ed = [r for r in expanded if r["adaptation_role"] == "adaptation_development"]
    old_aux, new_aux = load_features(MASKCLIP), load_features(DIAG)
    x = np.concatenate(
        (
            combine(HIST, ht, old_aux),
            combine(DIAG, at, new_aux),
            np.array([r["features"] for r in et]),
        )
    )
    dx = np.concatenate(
        (
            combine(HIST, hd, old_aux),
            combine(EXTRA, extra, old_aux),
            combine(DIAG, ad, new_aux),
            np.array([r["features"] for r in ed]),
        )
    )
    train = ht + at + et
    dev = hd + extra + [{**r, "split": "development"} for r in ad + ed]
    assert len(train) == 6480 and len(dev) == 2820
    assert not {r["group"] for r in train} & {r["group"] for r in dev}
    protocol = {
        "head_sha256": sha(HEAD),
        "split_sha256": sha(DIAG / "split_lock.json"),
        "expansion_sha256": sha(EXPAND / "manifest.json"),
        "seed": 20261104,
        "architecture": (
            "frozen linear logit plus 1030->32 GELU->1"
            " residual, final layer zero initialization"
        ),
        "anchor_coefficients": [0.1, 1.0],
        "checkpoints": [10, 30],
        "selection": "development940, common threshold; final criteria .20/.20",
    }
    write("protocol.json", protocol)
    x, dx = (x - mean) / std, (dx - mean) / std
    baseline = x @ theta[:-1] + theta[-1]
    db = dx @ theta[:-1] + theta[-1]
    xx = torch.from_numpy(x.astype(np.float32))
    dd = torch.from_numpy(dx.astype(np.float32))
    bb = torch.from_numpy(baseline.astype(np.float32))
    y = torch.tensor([r["label"] for r in train], dtype=torch.float32)
    weights = np.r_[balanced(ht) * 0.75, balanced(at + et) * 0.25] * len(train)
    ww = torch.tensor(weights, dtype=torch.float32)
    candidates = []
    states = []
    for anchor in (0.1, 1.0):
        torch.manual_seed(20261104)
        generator = torch.Generator().manual_seed(20261104)
        model = nn.Sequential(nn.Linear(1030, 32), nn.GELU(), nn.Linear(32, 1))
        nn.init.zeros_(model[-1].weight)
        nn.init.zeros_(model[-1].bias)
        optimizer = torch.optim.AdamW(model.parameters(), lr=0.0005, weight_decay=0.01)
        for epoch in range(1, 31):
            for idx in torch.randperm(len(train), generator=generator).split(128):
                residual = model(xx[idx]).flatten()
                loss = (
                    (
                        F.binary_cross_entropy_with_logits(
                            bb[idx] + residual, y[idx], reduction="none"
                        )
                        + anchor * residual.square()
                    )
                    * ww[idx]
                ).mean()
                assert torch.isfinite(loss)
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                nn.utils.clip_grad_norm_(
                    model.parameters(), 1.0, error_if_nonfinite=True
                )
                optimizer.step()
            if epoch in (10, 30):
                with torch.inference_mode():
                    values = (
                        (torch.from_numpy(db) + model(dd).flatten()).sigmoid().numpy()
                    )
                selection = select_scalar(dev, values)
                candidates.append(
                    {"anchor": anchor, "epoch": epoch, "selection": selection}
                )
                states.append(
                    {k: v.detach().clone() for k, v in model.state_dict().items()}
                )
                print(candidates[-1], flush=True)
    winner = min(
        range(len(candidates)), key=lambda i: candidates[i]["selection"]["rank"]
    )
    write(
        "frozen.json",
        {
            "winner": candidates[winner],
            "candidates": candidates,
            "theta": theta.tolist(),
            "mean": mean.tolist(),
            "std": std.tolist(),
            "residual_state": {k: v.tolist() for k, v in states[winner].items()},
        },
    )


if __name__ == "__main__":
    main()
