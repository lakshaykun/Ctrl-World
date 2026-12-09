#!/usr/bin/env python3
"""Train a first candidate-wise pairwise memory scorer from teacher comparisons.

Splits pair rows by episode_id to prevent windows from the same episode leaking
across train and validation. This evaluates preference prediction on held-out
episodes within the teacher-labelled pilot; it does NOT evaluate Ctrl-World
prediction quality or prove retrieval beats temporal/V1/V2 baselines.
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


class PairwiseScorer(nn.Module):
    def __init__(self, input_dim: int = 27, hidden1: int = 128, hidden2: int = 64):
        super().__init__()
        self.network = nn.Sequential(
            nn.Linear(input_dim, hidden1),
            nn.ReLU(),
            nn.Linear(hidden1, hidden2),
            nn.ReLU(),
            nn.Linear(hidden2, 1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.network(x).squeeze(-1)


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--pairs", type=Path,
                   default=Path("retrieval_data/teacher_pilot_500/analysis/teacher_pair_features.npz"))
    p.add_argument("--output-dir", type=Path,
                   default=Path("retrieval_data/teacher_pilot_500/scorer"))
    p.add_argument("--val-fraction", type=float, default=0.2)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--epochs", type=int, default=50)
    p.add_argument("--batch-size", type=int, default=256)
    p.add_argument("--learning-rate", type=float, default=1e-4)
    p.add_argument("--weight-decay", type=float, default=1e-4)
    p.add_argument("--margin", type=float, default=0.2)
    p.add_argument("--patience", type=int, default=8)
    p.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    return p.parse_args()


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def load_pairs(path: Path) -> tuple[np.ndarray, np.ndarray, list[dict[str, Any]]]:
    if not path.is_file():
        raise FileNotFoundError(f"Pair feature file not found: {path}")
    with np.load(path, allow_pickle=False) as z:
        required = {"preferred_features", "less_preferred_features", "metadata_json"}
        missing = required - set(z.files)
        if missing:
            raise ValueError(f"{path}: missing arrays {sorted(missing)}")
        preferred = np.asarray(z["preferred_features"], dtype=np.float32)
        less = np.asarray(z["less_preferred_features"], dtype=np.float32)
        metadata = [json.loads(str(x)) for x in z["metadata_json"].tolist()]

    if preferred.ndim != 2 or preferred.shape[1] != 27:
        raise ValueError(f"Expected preferred_features shape (N,27), got {preferred.shape}")
    if less.shape != preferred.shape:
        raise ValueError(f"Preferred/less-preferred shapes differ: {preferred.shape} vs {less.shape}")
    if len(metadata) != len(preferred):
        raise ValueError("Metadata count does not match pair count")
    if len(preferred) < 10:
        raise ValueError(f"Only {len(preferred)} pairs; too few for a useful split")
    if not np.isfinite(preferred).all() or not np.isfinite(less).all():
        raise ValueError("Pair features contain NaN or Inf")
    for i, row in enumerate(metadata):
        if not str(row.get("episode_id", "")):
            raise ValueError(f"Pair metadata row {i} has no episode_id")
    return preferred, less, metadata


def split_by_episode(metadata: list[dict[str, Any]], val_fraction: float,
                     seed: int) -> tuple[np.ndarray, np.ndarray, list[str], list[str]]:
    if not 0.05 <= val_fraction <= 0.5:
        raise ValueError("--val-fraction must be between 0.05 and 0.5")
    episode_ids = sorted({str(x["episode_id"]) for x in metadata})
    if len(episode_ids) < 2:
        raise ValueError("Need at least two distinct episodes for episode-level splitting")
    rng = np.random.default_rng(seed)
    shuffled = np.asarray(episode_ids, dtype=object)
    rng.shuffle(shuffled)
    n_val = max(1, int(round(len(shuffled) * val_fraction)))
    n_val = min(n_val, len(shuffled) - 1)
    val_episodes = set(str(x) for x in shuffled[:n_val])
    train_episodes = set(episode_ids) - val_episodes
    train_idx = np.asarray([i for i, x in enumerate(metadata)
                            if str(x["episode_id"]) in train_episodes], dtype=np.int64)
    val_idx = np.asarray([i for i, x in enumerate(metadata)
                          if str(x["episode_id"]) in val_episodes], dtype=np.int64)
    if not train_idx.size or not val_idx.size:
        raise RuntimeError("Episode split produced an empty partition")
    if train_episodes & val_episodes:
        raise AssertionError("Episode leakage across train/validation split")
    return train_idx, val_idx, sorted(train_episodes), sorted(val_episodes)


def pair_metrics(model: nn.Module, pref: torch.Tensor, less: torch.Tensor,
                 device: torch.device, margin: float) -> dict[str, float]:
    model.eval()
    with torch.no_grad():
        sp = model(pref.to(device))
        sl = model(less.to(device))
        diff = sp - sl
        loss = torch.relu(margin - diff).mean().item()
        return {
            "pair_accuracy": float((diff > 0).float().mean().item()),
            "mean_score_difference": float(diff.mean().item()),
            "median_score_difference": float(diff.median().item()),
            "margin_satisfaction": float((diff >= margin).float().mean().item()),
            "ranking_hinge_loss": float(loss),
        }


def main() -> None:
    args = parse_args()
    if args.epochs <= 0 or args.batch_size <= 0 or args.learning_rate <= 0:
        raise ValueError("epochs, batch-size and learning-rate must be positive")
    seed_everything(args.seed)

    preferred, less, metadata = load_pairs(args.pairs)
    train_idx, val_idx, train_eps, val_eps = split_by_episode(
        metadata, args.val_fraction, args.seed
    )

    # Fit standardization only on training pair features; apply unchanged to val.
    train_values = np.concatenate([preferred[train_idx], less[train_idx]], axis=0)
    mean = train_values.mean(axis=0).astype(np.float32)
    std = train_values.std(axis=0).astype(np.float32)
    std[std < 1e-6] = 1.0

    pref_norm = ((preferred - mean) / std).astype(np.float32)
    less_norm = ((less - mean) / std).astype(np.float32)

    train_pref = torch.from_numpy(pref_norm[train_idx])
    train_less = torch.from_numpy(less_norm[train_idx])
    val_pref = torch.from_numpy(pref_norm[val_idx])
    val_less = torch.from_numpy(less_norm[val_idx])

    device_name = args.device
    if device_name == "auto":
        device_name = "cuda" if torch.cuda.is_available() else "cpu"
    if device_name == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA requested but torch.cuda.is_available() is False")
    device = torch.device(device_name)

    dataset = TensorDataset(train_pref, train_less)
    generator = torch.Generator().manual_seed(args.seed)
    loader = DataLoader(dataset, batch_size=args.batch_size, shuffle=True,
                        generator=generator, drop_last=False)

    model = PairwiseScorer().to(device)
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=args.learning_rate, weight_decay=args.weight_decay
    )

    out_dir = args.output_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    best_val_loss = float("inf")
    best_epoch = 0
    epochs_without_improvement = 0
    history: list[dict[str, float]] = []

    print(f"Pairs: {len(preferred)} | episodes: {len(set(x['episode_id'] for x in metadata))}")
    print(f"Train: {len(train_idx)} pairs / {len(train_eps)} episodes")
    print(f"Validation: {len(val_idx)} pairs / {len(val_eps)} episodes")
    print(f"Episode overlap: {len(set(train_eps) & set(val_eps))}")
    print(f"Device: {device}")

    for epoch in range(1, args.epochs + 1):
        model.train()
        losses = []
        for batch_pref, batch_less in loader:
            batch_pref = batch_pref.to(device)
            batch_less = batch_less.to(device)
            score_pref = model(batch_pref)
            score_less = model(batch_less)
            loss = torch.relu(args.margin - (score_pref - score_less)).mean()
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
            losses.append(float(loss.detach().cpu().item()))

        train_loss = float(np.mean(losses))
        val_metrics = pair_metrics(model, val_pref, val_less, device, args.margin)
        row = {"epoch": float(epoch), "train_loss": train_loss, **{
            f"val_{k}": v for k, v in val_metrics.items()
        }}
        history.append(row)
        print(
            f"Epoch {epoch:03d} | train_loss={train_loss:.5f} "
            f"| val_pair_acc={val_metrics['pair_accuracy']:.4f} "
            f"| val_hinge={val_metrics['ranking_hinge_loss']:.5f} "
            f"| val_margin_sat={val_metrics['margin_satisfaction']:.4f}",
            flush=True,
        )

        if val_metrics["ranking_hinge_loss"] < best_val_loss - 1e-8:
            best_val_loss = val_metrics["ranking_hinge_loss"]
            best_epoch = epoch
            epochs_without_improvement = 0
            torch.save({
                "model_state_dict": model.state_dict(),
                "input_dim": 27,
                "hidden_dims": [128, 64],
                "feature_mean": mean,
                "feature_std": std,
                "best_epoch": best_epoch,
                "best_val_metrics": val_metrics,
                "training_config": vars(args) | {
                    "pairs": str(args.pairs),
                    "output_dir": str(args.output_dir),
                },
                "train_episode_ids": train_eps,
                "val_episode_ids": val_eps,
            }, out_dir / "best_pairwise_scorer.pt")
        else:
            epochs_without_improvement += 1
            if epochs_without_improvement >= args.patience:
                print(f"Early stopping after {args.patience} epochs without validation improvement.")
                break

    # Restore best checkpoint and save a concise report.
    checkpoint = torch.load(out_dir / "best_pairwise_scorer.pt", map_location=device,
                            weights_only=False)
    model.load_state_dict(checkpoint["model_state_dict"])
    final_val = pair_metrics(model, val_pref, val_less, device, args.margin)

    report = {
        "pairs_total": int(len(preferred)),
        "train_pairs": int(len(train_idx)),
        "validation_pairs": int(len(val_idx)),
        "train_episodes": len(train_eps),
        "validation_episodes": len(val_eps),
        "episode_overlap": len(set(train_eps) & set(val_eps)),
        "best_epoch": int(best_epoch),
        "best_validation_metrics": final_val,
        "training_history": history,
        "interpretation": (
            "This is pairwise preference prediction on held-out episodes from the teacher-labelled "
            "pilot. It is not a measurement of Ctrl-World future-prediction improvement and does "
            "not establish that learned retrieval beats fixed temporal, V1 or V2 retrieval."
        ),
    }
    (out_dir / "training_report.json").write_text(
        json.dumps(report, indent=2) + "\n", encoding="utf-8"
    )
    print("\nFinal held-out episode validation metrics:")
    print(json.dumps(final_val, indent=2))
    print(f"Saved checkpoint: {out_dir / 'best_pairwise_scorer.pt'}")
    print(f"Saved report: {out_dir / 'training_report.json'}")


if __name__ == "__main__":
    main()
