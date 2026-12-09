#!/usr/bin/env python3
"""Build context-aware pairwise memory-set examples from existing teacher labels.

For each one-memory swap, compare the complete six-memory anchor set with the
complete six-memory swapped set. The same five unchanged memories are therefore
visible to the scorer in both alternatives.

No Ctrl-World inference is performed.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--teacher-json", type=Path,
                   default=Path("retrieval_data/teacher_pilot_500/teacher_pairs_pilot.json"))
    p.add_argument("--feature-dir", type=Path, default=Path("retrieval_data/features"))
    p.add_argument("--split", choices=("train", "val"), default="train")
    p.add_argument("--output", type=Path,
                   default=Path("retrieval_data/teacher_pilot_500/analysis/contextual_set_pairs.npz"))
    p.add_argument("--tie-eps", type=float, default=1e-8)
    return p.parse_args()


def key_for(row: dict[str, Any]) -> tuple[str, str, int]:
    return (str(row["episode_id"]), str(row["annotation_file"]), int(row["current_index"]))


def load_feature_rows(feature_dir: Path, split: str,
                      teacher_pairs: list[dict[str, Any]]) -> dict[tuple[str, str, int], dict[str, np.ndarray]]:
    needed = {key_for(p) for p in teacher_pairs}
    found: dict[tuple[str, str, int], dict[str, np.ndarray]] = {}
    shard_paths = sorted((feature_dir / split).glob("shard_*.npz"))
    if not shard_paths:
        raise FileNotFoundError(f"No feature shards found under {feature_dir / split}")

    for shard_path in shard_paths:
        with np.load(shard_path, allow_pickle=False) as z:
            required = {"features", "episode_ids", "annotation_files", "current_indices", "candidate_indices"}
            missing = required - set(z.files)
            if missing:
                raise ValueError(f"{shard_path}: missing arrays {sorted(missing)}")
            n = len(z["episode_ids"])
            if z["features"].shape != (n, 24, 27):
                raise ValueError(f"{shard_path}: expected features shape {(n, 24, 27)}, got {z['features'].shape}")
            for i in range(n):
                key = (str(z["episode_ids"][i]), str(z["annotation_files"][i]), int(z["current_indices"][i]))
                if key not in needed:
                    continue
                if key in found:
                    raise ValueError(f"Duplicate feature window: {key}")
                feats = np.asarray(z["features"][i], dtype=np.float32)
                cands = np.asarray(z["candidate_indices"][i], dtype=np.int64)
                if not np.isfinite(feats).all() or cands.shape != (24,):
                    raise ValueError(f"Invalid feature row or candidate indices for {key}")
                found[key] = {"features": feats, "candidate_indices": cands}
        if len(found) == len(needed):
            break

    missing_keys = needed - set(found)
    if missing_keys:
        raise ValueError(f"Could not join {len(missing_keys)} teacher windows to feature shards; examples: {list(missing_keys)[:5]}")
    return found


def positions(value: Any, name: str, expected: int = 6) -> np.ndarray:
    arr = np.asarray(value, dtype=np.int64)
    if arr.shape != (expected,) or np.any(arr < 0) or np.any(arr >= 24):
        raise ValueError(f"{name} must contain {expected} candidate positions in [0,23]; got {arr}")
    if len(set(arr.tolist())) != expected:
        raise ValueError(f"{name} contains duplicate candidate positions: {arr}")
    return arr


def main() -> None:
    args = parse_args()
    if args.tie_eps < 0:
        raise ValueError("--tie-eps must be non-negative")
    with args.teacher_json.open("r", encoding="utf-8") as f:
        teacher = json.load(f)
    pairs = teacher.get("pairs")
    if not isinstance(pairs, list) or not pairs:
        raise ValueError("Teacher JSON must contain a non-empty 'pairs' list")

    feature_rows = load_feature_rows(args.feature_dir, args.split, pairs)
    preferred_sets, less_sets, metadata = [], [], []
    tie_count = 0

    for idx, pair in enumerate(pairs):
        key = key_for(pair)
        row = feature_rows[key]
        candidate_indices = row["candidate_indices"]
        features = row["features"]

        anchor = positions(pair.get("anchor_candidate_positions"), "anchor_candidate_positions")
        swapped = positions(pair.get("swapped_candidate_positions"), "swapped_candidate_positions")
        incoming_pos = int(pair["incoming_candidate_position"])
        outgoing_pos = int(pair["outgoing_candidate_position"])
        if not (0 <= incoming_pos < 24 and 0 <= outgoing_pos < 24):
            raise ValueError(f"Pair {idx}: incoming/outgoing position outside [0,23]")
        if incoming_pos == outgoing_pos:
            raise ValueError(f"Pair {idx}: incoming and outgoing positions are identical")

        # Confirm the teacher JSON's positions still point to the same frames
        # represented by the feature shard.
        if int(candidate_indices[incoming_pos]) != int(pair["incoming_candidate_frame_index"]):
            raise ValueError(f"Pair {idx}: incoming candidate frame mismatch")
        if int(candidate_indices[outgoing_pos]) != int(pair["outgoing_candidate_frame_index"]):
            raise ValueError(f"Pair {idx}: outgoing candidate frame mismatch")

        delta = float(pair["baseline_minus_swapped_mse"])
        if abs(delta) <= args.tie_eps:
            tie_count += 1
            continue

        # The swapped set must be exactly the anchor set with outgoing replaced
        # by incoming. Sorting preserves chronological memory order.
        if outgoing_pos not in anchor.tolist():
            raise ValueError(f"Pair {idx}: outgoing position is not in the anchor set")
        if incoming_pos in anchor.tolist():
            raise ValueError(f"Pair {idx}: incoming position is already in the anchor set")
        expected_swapped = anchor.copy()
        expected_swapped[np.where(expected_swapped == outgoing_pos)[0][0]] = incoming_pos
        expected_swapped.sort()
        if not np.array_equal(expected_swapped, np.sort(swapped)):
            raise ValueError(
                f"Pair {idx}: swapped positions are inconsistent with anchor replacement. "
                f"Expected {expected_swapped.tolist()}, got {np.sort(swapped).tolist()}"
            )

        baseline_set = features[np.sort(anchor)]
        swapped_set = features[np.sort(swapped)]
        if baseline_set.shape != (6, 27) or swapped_set.shape != (6, 27):
            raise AssertionError("Unexpected selected-set feature shape")

        # Positive delta means the swapped set has lower MSE and is preferred.
        if delta > 0:
            preferred_sets.append(swapped_set)
            less_sets.append(baseline_set)
            preferred_kind = "swapped"
        else:
            preferred_sets.append(baseline_set)
            less_sets.append(swapped_set)
            preferred_kind = "baseline"

        metadata.append(json.dumps({
            "episode_id": key[0],
            "annotation_file": key[1],
            "current_index": key[2],
            "teacher_window_index": int(pair.get("window_index", -1)),
            "incoming_candidate_position": incoming_pos,
            "outgoing_candidate_position": outgoing_pos,
            "incoming_candidate_frame_index": int(pair["incoming_candidate_frame_index"]),
            "outgoing_candidate_frame_index": int(pair["outgoing_candidate_frame_index"]),
            "baseline_minus_swapped_mse": delta,
            "preferred_set": preferred_kind,
            "anchor_candidate_positions": np.sort(anchor).tolist(),
            "swapped_candidate_positions": np.sort(swapped).tolist(),
        }, sort_keys=True))

    if not preferred_sets:
        raise ValueError("No non-tie comparisons remain after tie filtering")

    preferred_arr = np.stack(preferred_sets).astype(np.float32)
    less_arr = np.stack(less_sets).astype(np.float32)
    if preferred_arr.shape[1:] != (6, 27) or less_arr.shape != preferred_arr.shape:
        raise AssertionError(f"Unexpected output shapes: {preferred_arr.shape}, {less_arr.shape}")

    args.output.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        args.output,
        preferred_set_features=preferred_arr,
        less_preferred_set_features=less_arr,
        metadata_json=np.asarray(metadata),
    )

    episode_ids = {json.loads(x)["episode_id"] for x in metadata}
    print(f"Teacher comparisons: {len(pairs)}")
    print(f"Non-tie set comparisons: {len(metadata)}")
    print(f"Ties excluded: {tie_count}")
    print(f"Unique episodes represented: {len(episode_ids)}")
    print(f"Preferred set tensor: {preferred_arr.shape}")
    print(f"Less-preferred set tensor: {less_arr.shape}")
    print(f"Saved: {args.output}")
    print("NOTE: This creates context-aware training data; it does not train a model or measure Ctrl-World prediction improvement.")


if __name__ == "__main__":
    main()
