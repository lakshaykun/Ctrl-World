#!/usr/bin/env python3
"""Train a context-aware DeepSets scorer on complete six-memory comparisons.

Each teacher comparison contains a preferred and less-preferred memory set,
each with shape (6, 27). The model encodes all six memories, aggregates their
representations using mean and max pooling, and scores the complete set.

The train/validation split is episode-disjoint. This measures preference
prediction on held-out episodes, not Ctrl-World future-prediction improvement.
"""
from __future__ import annotations

import argparse
import json
import random
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset


class SetScorer(nn.Module):
    """Permutation-invariant scorer for a set of six 27-D memory features."""

    def __init__(self, feature_dim: int = 27, memory_hidden: int = 128,
                 set_hidden: int = 128):
        super().__init__()
        self.memory_encoder = nn.Sequential(
            nn.Linear(feature_dim, memory_hidden),
            nn.ReLU(),
            nn.Linear(memory_hidden, memory_hidden),
            nn.ReLU(),
        )
        self.set_scorer = nn.Sequential(
            nn.Linear(memory_hidden * 2, set_hidden),
            nn.ReLU(),
            nn.Linear(set_hidden, 64),
            nn.ReLU(),
            nn.Linear(64, 1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (batch, 6 memories, 27 features)
        if x.ndim != 3 or x.shape[1:] != (6, 27):
            raise ValueError(f"Expected input shape (B,6,27), got {tuple(x.shape)}")
        encoded = self.memory_encoder(x)          # (B, 6, 128)
        mean_pool = encoded.mean(dim=1)           # (B, 128)
        max_pool = encoded.max(dim=1).values      # (B, 128)
        pooled = torch.cat([mean_pool, max_pool], dim=-1)
        return self.set_scorer(pooled).squeeze(-1)


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--pairs", type=Path,
                   default=Path("retrieval_data/teacher_pilot_500/analysis/contextual_set_pairs.npz"))
    p.add_argument("--output-dir", type=Path,
                   default=Path("retrieval_data/teacher_pilot_500/contextual_scorer"))
    p.add_argument("--val-fraction", type=float, default=0.2)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--epochs", type=int, default=60)
    p.add_argument("--batch-size", type=int, default=128)
    p.add_argument("--learning-rate", type=float, default=1e-4)
    p.add_argument("--weight-decay", type=float, default=1e-4)
    p.add_argument("--margin", type=float, default=0.2)
    p.add_argument("--patience", type=int, default=10)
    p.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    return p.parse_args()


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def load_data(path: Path):
    if not path.is_file():
        raise FileNotFoundError(f"Contextual pair file not found: {path}")
    with np.load(path, allow_pickle=False) as z:
        required = {
            "preferred_set_features",
            "less_preferred_set_features",
            "metadata_json",
        }
        missing = required - set(z.files)
        if missing:
            raise ValueError(f"Missing arrays in {path}: {sorted(missing)}")
        preferred = np.asarray(z["preferred_set_features"], dtype=np.float32)
        less = np.asarray(z["less_preferred_set_features"], dtype=np.float32)
        metadata = [json.loads(str(x)) for x in z["metadata_json"].tolist()]

    if preferred.ndim != 3 or preferred.shape[1:] != (6, 27):
        raise ValueError(f"Expected preferred shape (N,6,27), got {preferred.shape}")
    if less.shape != preferred.shape:
        raise ValueError(f"Preferred/less shapes differ: {preferred.shape} vs {less.shape}")
    if len(metadata) != len(preferred):
        raise ValueError("Metadata count does not match comparison count")
    if not np.isfinite(preferred).all() or not np.isfinite(less).all():
        raise ValueError("Input features contain NaN or Inf")
    for i, row in enumerate(metadata):
        if not str(row.get("episode_id", "")):
            raise ValueError(f"Metadata row {i} has no episode_id")
    if len(preferred) < 10:
        raise ValueError("Too few comparisons to train a scorer")
    return preferred, less, metadata


def split_by_episode(metadata: list[dict[str, Any]], fraction: float, seed: int):
    if not 0.05 <= fraction <= 0.5:
        raise ValueError("--val-fraction must be between 0.05 and 0.5")
    episodes = sorted({str(x["episode_id"]) for x in metadata})
    if len(episodes) < 2:
        raise ValueError("Need at least two episodes for episode-disjoint splitting")
    shuffled = np.asarray(episodes, dtype=object)
    np.random.default_rng(seed).shuffle(shuffled)
    n_val = max(1, int(round(len(shuffled) * fraction)))
    n_val = min(n_val, len(shuffled) - 1)
    val_eps = set(str(x) for x in shuffled[:n_val])
    train_eps = set(episodes) - val_eps
    train_idx = np.asarray([i for i, x in enumerate(metadata)
                            if str(x["episode_id"]) in train_eps], dtype=np.int64)
    val_idx = np.asarray([i for i, x in enumerate(metadata)
                          if str(x["episode_id"]) in val_eps], dtype=np.int64)
    if not len(train_idx) or not len(val_idx):
        raise RuntimeError("Empty train or validation split")
    if train_eps & val_eps:
        raise AssertionError("Episode leakage detected")
    return train_idx, val_idx, sorted(train_eps), sorted(val_eps)


def metrics(model, pref, less, device, margin):
    model.eval()
    with torch.no_grad():
        sp = model(pref.to(device))
        sl = model(less.to(device))
        diff = sp - sl
        return {
            "pair_accuracy": float((diff > 0).float().mean().item()),
            "mean_score_difference": float(diff.mean().item()),
            "median_score_difference": float(diff.median().item()),
            "margin_satisfaction": float((diff >= margin).float().mean().item()),
            "ranking_hinge_loss": float(torch.relu(margin - diff).mean().item()),
        }


def main() -> None:
    args = parse_args()
    if args.epochs <= 0 or args.batch_size <= 0 or args.learning_rate <= 0:
        raise ValueError("epochs, batch-size and learning-rate must be positive")
    seed_everything(args.seed)

    preferred, less, metadata = load_data(args.pairs)
    train_idx, val_idx, train_eps, val_eps = split_by_episode(
        metadata, args.val_fraction, args.seed
    )

    # Fit one feature-wise normalization using training examples only.
    train_values = np.concatenate([
        preferred[train_idx].reshape(-1, 27),
        less[train_idx].reshape(-1, 27),
    ], axis=0)
    mean = train_values.mean(axis=0).astype(np.float32)
    std = train_values.std(axis=0).astype(np.float32)
    std[std < 1e-6] = 1.0

    pref_norm = ((preferred - mean[None, None, :]) / std[None, None, :]).astype(np.float32)
    less_norm = ((less - mean[None, None, :]) / std[None, None, :]).astype(np.float32)

    train_pref = torch.from_numpy(pref_norm[train_idx])
    train_less = torch.from_numpy(less_norm[train_idx])
    val_pref = torch.from_numpy(pref_norm[val_idx])
    val_less = torch.from_numpy(less_norm[val_idx])

    device_name = args.device
    if device_name == "auto":
        device_name = "cuda" if torch.cuda.is_available() else "cpu"
    if device_name == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA requested but CUDA is unavailable")
    device = torch.device(device_name)

    loader = DataLoader(
        TensorDataset(train_pref, train_less),
        batch_size=args.batch_size,
        shuffle=True,
        generator=torch.Generator().manual_seed(args.seed),
        drop_last=False,
    )

    model = SetScorer().to(device)
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=args.learning_rate, weight_decay=args.weight_decay
    )
    args.output_dir.mkdir(parents=True, exist_ok=True)

    best_loss = float("inf")
    best_epoch = 0
    stale = 0
    history = []

    print(f"Comparisons: {len(preferred)} | episodes: {len(set(x['episode_id'] for x in metadata))}")
    print(f"Train: {len(train_idx)} comparisons / {len(train_eps)} episodes")
    print(f"Validation: {len(val_idx)} comparisons / {len(val_eps)} episodes")
    print(f"Episode overlap: {len(set(train_eps) & set(val_eps))}")
    print(f"Preferred/less-preferred tensor: {preferred.shape}")
    print(f"Device: {device}")

    for epoch in range(1, args.epochs + 1):
        model.train()
        losses = []
        for batch_pref, batch_less in loader:
            batch_pref = batch_pref.to(device)
            batch_less = batch_less.to(device)
            diff = model(batch_pref) - model(batch_less)
            loss = torch.relu(args.margin - diff).mean()
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
            losses.append(float(loss.detach().cpu().item()))

        train_loss = float(np.mean(losses))
        val_metrics = metrics(model, val_pref, val_less, device, args.margin)
        history.append({"epoch": epoch, "train_loss": train_loss, **{
            f"val_{k}": v for k, v in val_metrics.items()
        }})
        print(
            f"Epoch {epoch:03d} | train_loss={train_loss:.5f} "
            f"| val_pair_acc={val_metrics['pair_accuracy']:.4f} "
            f"| val_hinge={val_metrics['ranking_hinge_loss']:.5f} "
            f"| val_margin_sat={val_metrics['margin_satisfaction']:.4f}",
            flush=True,
        )

        if val_metrics["ranking_hinge_loss"] < best_loss - 1e-8:
            best_loss = val_metrics["ranking_hinge_loss"]
            best_epoch = epoch
            stale = 0
            torch.save({
                "model_state_dict": model.state_dict(),
                "model_type": "DeepSets mean-max pooling",
                "input_shape": [6, 27],
                "memory_hidden": 128,
                "set_hidden": 128,
                "feature_mean": mean,
                "feature_std": std,
                "best_epoch": best_epoch,
                "best_val_metrics": val_metrics,
                "training_config": {
                    "pairs": str(args.pairs),
                    "output_dir": str(args.output_dir),
                    "val_fraction": args.val_fraction,
                    "seed": args.seed,
                    "epochs": args.epochs,
                    "batch_size": args.batch_size,
                    "learning_rate": args.learning_rate,
                    "weight_decay": args.weight_decay,
                    "margin": args.margin,
                    "patience": args.patience,
                    "device": str(device),
                },
                "train_episode_ids": train_eps,
                "val_episode_ids": val_eps,
            }, args.output_dir / "best_contextual_set_scorer.pt")
        else:
            stale += 1
            if stale >= args.patience:
                print(f"Early stopping after {args.patience} epochs without validation improvement.")
                break

    checkpoint = torch.load(
        args.output_dir / "best_contextual_set_scorer.pt",
        map_location=device,
        weights_only=False,
    )
    model.load_state_dict(checkpoint["model_state_dict"])
    final_metrics = metrics(model, val_pref, val_less, device, args.margin)

    report = {
        "comparisons_total": int(len(preferred)),
        "train_comparisons": int(len(train_idx)),
        "validation_comparisons": int(len(val_idx)),
        "train_episodes": len(train_eps),
        "validation_episodes": len(val_eps),
        "episode_overlap": len(set(train_eps) & set(val_eps)),
        "best_epoch": int(best_epoch),
        "best_validation_metrics": final_metrics,
        "training_history": history,
        "model": "DeepSets with per-memory MLP encoder and mean/max pooling",
        "interpretation": (
            "This evaluates pairwise preference prediction on held-out episodes using complete "
            "six-memory sets. It is not a measurement of Ctrl-World future-prediction improvement "
            "and does not establish superiority over fixed temporal, V1 or V2 retrieval."
        ),
    }
    (args.output_dir / "training_report.json").write_text(
        json.dumps(report, indent=2) + "\n", encoding="utf-8"
    )
    print("\nFinal held-out episode validation metrics:")
    print(json.dumps(final_metrics, indent=2))
    print(f"Saved checkpoint: {args.output_dir / 'best_contextual_set_scorer.pt'}")
    print(f"Saved report: {args.output_dir / 'training_report.json'}")


if __name__ == "__main__":
    main()
