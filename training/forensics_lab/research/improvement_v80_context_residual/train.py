# Bootstrap local model paths or environment before importing dependencies.
# ruff: noqa: E402
"""Train contextual nonlinear corrections on the fixed exposed-development split."""

import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from scipy.special import expit

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT))
from research.improvement_v57_exposed_diagnostic.adapt import balanced, read, sha
from research.improvement_v75_spatial_head.train import fixed_selection
from research.improvement_v80_context_residual.head_network import ContextResidual
from research.scalar_head_selection import select_scalar


def save(name, value):
    (HERE / name).write_text(
        json.dumps(value, indent=2, allow_nan=False), encoding="utf-8"
    )


def main():
    torch.set_num_threads(4)
    assert torch.cuda.is_available()
    lock = read(HERE / "prelaunch_lock.json")
    for path, digest in lock["inputs"].items():
        assert sha(ROOT / path) == digest, path
    assert lock["features_sha256"] == sha(HERE / "features.npy")
    assert lock["rows_sha256"] == sha(HERE / "rows.jsonl")
    assert not (HERE / "frozen.json").exists()
    method = lock["method"]
    rows = [
        json.loads(line) for line in (HERE / "rows.jsonl").read_bytes().splitlines()
    ]
    ix = {
        s: np.array([i for i, r in enumerate(rows) if r["split"] == s])
        for s in ("training", "development", "comparison")
    }
    assert [len(v) for v in ix.values()] == [8280, 3420, 600]
    groups = {s: {rows[i]["group"] for i in indices} for s, indices in ix.items()}
    assert all(
        not groups[a] & groups[b]
        for a, b in [
            ("training", "development"),
            ("training", "comparison"),
            ("development", "comparison"),
        ]
    )
    raw = np.load(HERE / "features.npy", allow_pickle=False).astype(np.float64)
    assert raw.shape == (12300, 1536) and np.isfinite(raw).all()
    mean = raw[ix["training"]].mean(0)
    std = np.maximum(raw[ix["training"]].std(0), 1e-6)
    x = torch.tensor(((raw - mean) / std).astype(np.float32), device="cuda")
    offset = torch.tensor(
        [r["base_logit"] for r in rows], dtype=torch.float32, device="cuda"
    )
    label = torch.tensor([r["label"] for r in rows], dtype=torch.float32, device="cuda")
    train_rows = [rows[i] for i in ix["training"]]
    weights = np.zeros(len(train_rows))
    for bucket, proportion in method["weights"].items():
        positions = [
            i for i, r in enumerate(train_rows) if r["origin_bucket"] == bucket
        ]
        weights[positions] = balanced([train_rows[i] for i in positions]) * proportion
    assert abs(weights.sum() - 1) < 1e-12
    weights = torch.tensor(weights * len(weights), dtype=torch.float32, device="cuda")
    lookup = {(r["id"], r["condition"]): i for i, r in enumerate(train_rows)}
    bundles = np.array(
        [
            [lookup[r["id"], c] for c in ("original", "jpeg90", "jpeg85")]
            for r in train_rows
            if r["condition"] == "original"
        ]
    )
    assert bundles.shape == (2760, 3)
    development = [rows[i] for i in ix["development"]]
    selection_rows = [
        {
            **r,
            "dataset": r["dataset"]
            + (
                "|exposed_v7"
                if r["origin_bucket"] == "exposed_v7"
                else "|prior_development"
            ),
        }
        for r in development
    ]
    base_head = HERE.parent / "improvement_v71_pair_refinement/frozen.json"
    cutoff = read(base_head)["winner"]["selection"]["threshold"]
    baseline = np.array([r["base_score"] for r in development])
    candidates = [
        {
            "mode": "baseline",
            "selection": fixed_selection(selection_rows, baseline, cutoff),
        }
    ]
    states = [None]
    started = time.perf_counter()
    for width in method["widths"]:
        for paired_weight in method["paired"]:
            torch.manual_seed(method["seed"])
            torch.cuda.manual_seed_all(method["seed"])
            model = ContextResidual(width).cuda()
            optimizer = torch.optim.AdamW(
                model.parameters(),
                lr=method["learning_rate"],
                weight_decay=method["weight_decay"],
            )
            rng = np.random.default_rng(method["seed"])
            for epoch in range(1, method["epochs"] + 1):
                model.train()
                losses = []
                order = rng.permutation(len(bundles))
                for start in range(0, len(order), method["groups_per_batch"]):
                    local = bundles[
                        order[start : start + method["groups_per_batch"]]
                    ].flatten()
                    indices = ix["training"][local]
                    w = weights[local]
                    logit = model(x[indices], offset[indices])
                    classification = (
                        F.binary_cross_entropy_with_logits(
                            logit, label[indices], reduction="none"
                        )
                        * w
                    ).mean()
                    views = logit.reshape(-1, 3)
                    consistency = (
                        (((views[:, 1:] - views[:, :1]) ** 2).mean(1))
                        * w.reshape(-1, 3).mean(1)
                    ).mean()
                    loss = classification + paired_weight * consistency
                    assert torch.isfinite(loss)
                    optimizer.zero_grad(set_to_none=True)
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(
                        model.parameters(), 5.0, error_if_nonfinite=True
                    )
                    optimizer.step()
                    losses.append(float(loss.detach()))
                if epoch in method["selection_epochs"]:
                    model.eval()
                    with torch.inference_mode():
                        scores = expit(
                            model(x[ix["development"]], offset[ix["development"]])
                            .cpu()
                            .numpy()
                            .astype(np.float64)
                        )
                    selection = select_scalar(
                        selection_rows, scores, fpr_target=0.15, fnr_target=0.15
                    )
                    candidate = {
                        "mode": "context_residual",
                        "width": width,
                        "paired": paired_weight,
                        "epoch": epoch,
                        "selection": selection,
                    }
                    candidates.append(candidate)
                    states.append(
                        {
                            k: v.detach().cpu().clone()
                            for k, v in model.state_dict().items()
                        }
                    )
                    print(json.dumps(candidate), flush=True)
                progress = {
                    "width": width,
                    "paired": paired_weight,
                    "epoch": epoch,
                    "mean_training_loss": float(np.mean(losses)),
                    "seconds": time.perf_counter() - started,
                }
                save("progress.json", progress)
    best = min(range(len(candidates)), key=lambda i: candidates[i]["selection"]["rank"])
    winner, state = candidates[best], states[best]
    frozen = {
        "head_type": "maskclip_context_residual",
        "base_head_path": str(base_head.relative_to(ROOT)),
        "base_head_sha256": sha(base_head),
        "mean": mean.tolist(),
        "std": std.tolist(),
        "winner": winner,
        "candidates": candidates,
        "prelaunch_lock_sha256": sha(HERE / "prelaunch_lock.json"),
        "state": None if state is None else {k: v.tolist() for k, v in state.items()},
    }
    save("frozen.json", frozen)


if __name__ == "__main__":
    main()
