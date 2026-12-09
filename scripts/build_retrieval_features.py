#!/usr/bin/env python3
"""Build CPU-only candidate-memory features for Ctrl-World V3.

Reads the Stage-1 JSONL manifests and episode annotations. Does NOT load video
latents, instantiate Ctrl-World, or use target visual latents as scorer inputs.

Per candidate feature (27D):
  [0:7]   normalized candidate state
  [7:14]  normalized current state
  [14:21] normalized candidate-minus-current state
  [21:26] normalized RMS distance to each of the five action-conditioned states
  [26]    normalized candidate age (0 oldest, 1 newest)

State differences use the repository percentile normalization directly. The exact
rotation parameterization is not established by the repository extraction code, so
this first feature version deliberately does not assume Euler-angle wrapping.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np

FEATURE_VERSION = "ctrl_world_v3_candidate_features_v1"
FEATURE_DIM = 27


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--dataset-root", type=Path, default=Path("dataset_example/droid"))
    p.add_argument("--manifest-dir", type=Path, default=Path("retrieval_data/manifests"))
    p.add_argument("--stats", type=Path, default=Path("dataset_meta_info/droid/stat.json"))
    p.add_argument("--output-dir", type=Path, default=Path("retrieval_data/features"))
    p.add_argument("--shard-size", type=int, default=2048)
    p.add_argument("--max-windows", type=int, default=0, help="Per split; 0 means all windows")
    p.add_argument("--eps", type=float, default=1e-8)
    return p.parse_args()


def load_stats(path: Path) -> tuple[np.ndarray, np.ndarray]:
    with path.open("r", encoding="utf-8") as f:
        obj = json.load(f)
    lo = np.asarray(obj["state_01"], dtype=np.float32)
    hi = np.asarray(obj["state_99"], dtype=np.float32)
    if lo.shape != (7,) or hi.shape != (7,):
        raise ValueError(f"Expected state_01/state_99 shape (7,), got {lo.shape}/{hi.shape}")
    if not np.isfinite(lo).all() or not np.isfinite(hi).all():
        raise ValueError("Normalization statistics contain non-finite values")
    if np.any(hi <= lo):
        raise ValueError("Every state_99 value must be greater than state_01")
    return lo, hi


def normalize_state(x: np.ndarray, lo: np.ndarray, hi: np.ndarray, eps: float) -> np.ndarray:
    y = 2.0 * (x - lo) / (hi - lo + eps) - 1.0
    return np.clip(y, -1.0, 1.0).astype(np.float32, copy=False)


def load_annotation(dataset_root: Path, rel_path: str, cache: dict[str, dict[str, Any]]):
    if rel_path not in cache:
        path = dataset_root / rel_path
        with path.open("r", encoding="utf-8") as f:
            ann = json.load(f)
        states = np.asarray(ann.get("states"), dtype=np.float32)
        if states.ndim != 2 or states.shape[1] != 7:
            raise ValueError(f"{path}: expected states shape (T,7), got {states.shape}")
        if not np.isfinite(states).all():
            raise ValueError(f"{path}: states contain NaN/Inf")
        if len(states) != int(ann["video_length"]):
            raise ValueError(f"{path}: states/video_length mismatch")
        cache[rel_path] = {"states": states}
    return cache[rel_path]


def make_window_features(record: dict[str, Any], states: np.ndarray,
                         lo: np.ndarray, hi: np.ndarray, eps: float) -> np.ndarray:
    cand_idx = np.asarray(record["candidate_indices"], dtype=np.int64)
    cur_idx = int(record["current_index"])
    target_idx = np.asarray(record["target_indices"], dtype=np.int64)
    if cand_idx.shape != (24,):
        raise ValueError(f"Expected 24 candidates, got {cand_idx.shape}")
    if target_idx.shape != (5,):
        raise ValueError(f"Expected 5 target/action states, got {target_idx.shape}")
    if cand_idx[-1] >= cur_idx or target_idx[0] != cur_idx:
        raise ValueError("Candidate/current/target temporal ordering is invalid")

    cand = states[cand_idx]
    current = states[cur_idx]
    action_states = states[target_idx]

    cand_n = normalize_state(cand, lo, hi, eps)
    current_n = normalize_state(current, lo, hi, eps)

    # Relative candidate-to-current state in the repository-normalized space.
    delta_n = np.clip(cand_n - current_n[None, :], -2.0, 2.0).astype(np.float32)

    # Candidate-to-action-state distances: 5 values, one per action-conditioned
    # state. Use the same percentile scaling as the repository.
    action_n = normalize_state(action_states, lo, hi, eps)
    action_delta_n = (cand_n[:, None, :] - action_n[None, :, :]) / 2.0
    action_dist = np.sqrt(np.mean(np.square(action_delta_n), axis=-1)).astype(np.float32)

    # Candidate indices are oldest-to-newest. Age feature increases toward now.
    age = np.linspace(0.0, 1.0, len(cand_idx), dtype=np.float32)[:, None]

    features = np.concatenate(
        [cand_n, np.broadcast_to(current_n, cand_n.shape), delta_n, action_dist, age],
        axis=1,
    ).astype(np.float32, copy=False)
    if features.shape != (24, FEATURE_DIM):
        raise AssertionError(f"Unexpected feature shape: {features.shape}")
    if not np.isfinite(features).all():
        raise ValueError("Generated feature array contains NaN/Inf")
    return features


def write_shard(out_dir: Path, split: str, shard_idx: int, features: list[np.ndarray],
                records: list[dict[str, Any]]) -> Path:
    out = out_dir / split / f"shard_{shard_idx:05d}.npz"
    out.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        out,
        features=np.stack(features).astype(np.float32),
        episode_ids=np.asarray([str(r["episode_id"]) for r in records]),
        annotation_files=np.asarray([r["annotation_file"] for r in records]),
        current_indices=np.asarray([r["current_index"] for r in records], dtype=np.int32),
        candidate_indices=np.asarray([r["candidate_indices"] for r in records], dtype=np.int32),
        target_indices=np.asarray([r["target_indices"] for r in records], dtype=np.int32),
    )
    return out


def process_split(split: str, args: argparse.Namespace, lo: np.ndarray, hi: np.ndarray) -> dict[str, Any]:
    manifest = args.manifest_dir / f"{split}.jsonl"
    if not manifest.is_file():
        raise FileNotFoundError(manifest)
    out_dir = args.output_dir
    cache: dict[str, dict[str, Any]] = {}
    feature_batch: list[np.ndarray] = []
    record_batch: list[dict[str, Any]] = []
    shard_idx = 0
    windows = 0
    shards: list[str] = []

    with manifest.open("r", encoding="utf-8") as f:
        for line_no, line in enumerate(f, start=1):
            if not line.strip():
                continue
            if args.max_windows and windows >= args.max_windows:
                break
            record = json.loads(line)
            ann = load_annotation(args.dataset_root, record["annotation_file"], cache)
            x = make_window_features(record, ann["states"], lo, hi, args.eps)
            feature_batch.append(x)
            record_batch.append(record)
            windows += 1
            if len(feature_batch) >= args.shard_size:
                path = write_shard(out_dir, split, shard_idx, feature_batch, record_batch)
                shards.append(str(path))
                shard_idx += 1
                feature_batch, record_batch = [], []
            # Keep only the currently used episode annotation in memory.
            if len(cache) > 2:
                keep = record["annotation_file"]
                cache = {keep: cache[keep]}

    if feature_batch:
        path = write_shard(out_dir, split, shard_idx, feature_batch, record_batch)
        shards.append(str(path))

    return {"split": split, "windows_written": windows, "shards_written": len(shards),
            "feature_shape_per_window": [24, FEATURE_DIM], "shards": shards}


def main() -> None:
    args = parse_args()
    if args.shard_size <= 0:
        raise ValueError("--shard-size must be positive")
    if not args.dataset_root.is_dir():
        raise FileNotFoundError(args.dataset_root)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    lo, hi = load_stats(args.stats)
    summary = {
        "feature_version": FEATURE_VERSION,
        "feature_dim": FEATURE_DIM,
        "feature_layout": {
            "candidate_state_normalized": [0, 7],
            "current_state_normalized": [7, 14],
            "candidate_minus_current_normalized": [14, 21],
            "distance_to_each_of_five_action_states": [21, 26],
            "candidate_age_oldest_to_newest": [26, 27],
        },
        "state_normalization": "repository state_01/state_99 percentile bounds; clipped to [-1,1]",
        "state_difference": "direct difference in repository-normalized state space; no rotation wrapping assumed",
        "target_visual_latents_used_as_features": False,
        "candidate_count": 24,
        "action_state_count": 5,
        "shard_size": args.shard_size,
        "normalization_state_01": lo.tolist(),
        "normalization_state_99": hi.tolist(),
        "splits": {},
    }
    for split in ("train", "val"):
        print(f"Building {split} features...", flush=True)
        summary["splits"][split] = process_split(split, args, lo, hi)
        print(f"{split}: {summary['splits'][split]['windows_written']:,} windows, "
              f"{summary['splits'][split]['shards_written']} shards", flush=True)
    summary_path = args.output_dir / "feature_summary.json"
    summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"\nFeature summary saved: {summary_path}")


if __name__ == "__main__":
    main()
