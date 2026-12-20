#!/usr/bin/env python3
"""Analyze contextual teacher swaps and join preferences to candidate features.

The teacher pilot's window_index is local to the selected pilot subset. This
script deliberately joins by (episode_id, annotation_file, current_index), then
checks the complete candidate_indices array before using a feature row.

Outputs:
  window_consistency.json: per-window and aggregate swap consistency.
  teacher_pair_features.npz: pairwise preferred/less-preferred 27-D features.
Ties within --tie-eps are analyzed but excluded from the pairwise training file.
"""
from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--teacher-json", type=Path,
                   default=Path("retrieval_data/teacher_pilot_50/teacher_pairs_pilot.json"))
    p.add_argument("--feature-dir", type=Path, default=Path("retrieval_data/features"))
    p.add_argument("--split", choices=("train", "val"), default="train")
    p.add_argument("--output-dir", type=Path, default=Path("retrieval_data/teacher_pilot_50/analysis"))
    p.add_argument("--tie-eps", type=float, default=1e-8,
                   help="Absolute baseline-minus-swapped MSE at or below which a pair is a tie")
    return p.parse_args()


def window_key(row: dict[str, Any]) -> tuple[str, str, int]:
    return (str(row["episode_id"]), str(row["annotation_file"]), int(row["current_index"]))


def load_teacher(path: Path) -> dict[str, Any]:
    if not path.is_file():
        raise FileNotFoundError(f"Teacher-label JSON not found: {path}")
    with path.open("r", encoding="utf-8") as f:
        obj = json.load(f)
    if not isinstance(obj.get("pairs"), list) or not isinstance(obj.get("windows"), list):
        raise ValueError("Teacher JSON must contain 'pairs' and 'windows' arrays")
    return obj


def collect_needed_features(feature_dir: Path, split: str,
                            pairs: list[dict[str, Any]]) -> dict[tuple[str, str, int], dict[str, Any]]:
    needed = {window_key(p) for p in pairs}
    found: dict[tuple[str, str, int], dict[str, Any]] = {}
    shard_dir = feature_dir / split
    shards = sorted(shard_dir.glob("shard_*.npz"))
    if not shards:
        raise FileNotFoundError(f"No feature shards found under {shard_dir}")

    for shard_path in shards:
        with np.load(shard_path, allow_pickle=False) as z:
            required = {"features", "episode_ids", "annotation_files", "current_indices", "candidate_indices"}
            missing = required - set(z.files)
            if missing:
                raise ValueError(f"{shard_path}: missing arrays {sorted(missing)}")
            features = z["features"]
            episode_ids = z["episode_ids"]
            annotation_files = z["annotation_files"]
            current_indices = z["current_indices"]
            candidate_indices = z["candidate_indices"]
            n = len(episode_ids)
            if features.shape != (n, 24, 27):
                raise ValueError(f"{shard_path}: expected features {(n, 24, 27)}, got {features.shape}")
            if not (len(annotation_files) == len(current_indices) == len(candidate_indices) == n):
                raise ValueError(f"{shard_path}: metadata length mismatch")
            for i in range(n):
                key = (str(episode_ids[i]), str(annotation_files[i]), int(current_indices[i]))
                if key not in needed:
                    continue
                if key in found:
                    raise ValueError(f"Duplicate feature window across shards: {key}")
                row_features = np.asarray(features[i], dtype=np.float32)
                if not np.isfinite(row_features).all():
                    raise ValueError(f"Non-finite candidate features for {key}")
                found[key] = {
                    "features": row_features,
                    "candidate_indices": np.asarray(candidate_indices[i], dtype=np.int64),
                }
        if len(found) == len(needed):
            break

    missing_keys = needed - set(found)
    if missing_keys:
        examples = sorted(missing_keys)[:5]
        raise ValueError(f"Could not find {len(missing_keys)} pilot windows in {split} features. Examples: {examples}")
    return found


def main() -> None:
    args = parse_args()
    if args.tie_eps < 0:
        raise ValueError("--tie-eps must be non-negative")
    teacher = load_teacher(args.teacher_json)
    pairs = teacher["pairs"]
    if not pairs:
        raise ValueError("Teacher file contains no pair comparisons")

    feature_rows = collect_needed_features(args.feature_dir, args.split, pairs)

    grouped: dict[tuple[str, str, int], list[dict[str, Any]]] = defaultdict(list)
    preferred_features: list[np.ndarray] = []
    less_features: list[np.ndarray] = []
    metadata: list[str] = []
    tie_count = 0

    for pair_idx, pair in enumerate(pairs):
        key = window_key(pair)
        feature_row = feature_rows[key]
        candidates = feature_row["candidate_indices"]
        incoming = int(pair["incoming_candidate_position"])
        outgoing = int(pair["outgoing_candidate_position"])
        if not (0 <= incoming < 24 and 0 <= outgoing < 24) or incoming == outgoing:
            raise ValueError(f"Pair {pair_idx}: invalid incoming/outgoing candidate positions")
        if int(candidates[incoming]) != int(pair["incoming_candidate_frame_index"]):
            raise ValueError(f"Pair {pair_idx}: incoming position/frame mismatch for {key}")
        if int(candidates[outgoing]) != int(pair["outgoing_candidate_frame_index"]):
            raise ValueError(f"Pair {pair_idx}: outgoing position/frame mismatch for {key}")

        delta = float(pair["baseline_minus_swapped_mse"])
        is_tie = abs(delta) <= args.tie_eps
        outcome = "tie" if is_tie else ("improved" if delta > 0 else "worsened")
        grouped[key].append({"delta": delta, "outcome": outcome})
        if is_tie:
            tie_count += 1
            continue

        preferred_pos = int(pair["preferred_candidate_position"])
        less_pos = int(pair["less_preferred_candidate_position"])
        expected_preferred = incoming if delta > 0 else outgoing
        expected_less = outgoing if delta > 0 else incoming
        if preferred_pos != expected_preferred or less_pos != expected_less:
            raise ValueError(f"Pair {pair_idx}: stored preference conflicts with MSE sign")
        preferred_features.append(feature_row["features"][preferred_pos])
        less_features.append(feature_row["features"][less_pos])
        metadata.append(json.dumps({
            "episode_id": key[0],
            "annotation_file": key[1],
            "current_index": key[2],
            "teacher_window_index": int(pair["window_index"]),
            "incoming_candidate_position": incoming,
            "outgoing_candidate_position": outgoing,
            "incoming_frame_index": int(pair["incoming_candidate_frame_index"]),
            "outgoing_frame_index": int(pair["outgoing_candidate_frame_index"]),
            "baseline_minus_swapped_mse": delta,
        }, ensure_ascii=False))

    per_window = []
    category_counts = defaultdict(int)
    for key, rows in grouped.items():
        outcomes = [r["outcome"] for r in rows]
        non_ties = [x for x in outcomes if x != "tie"]
        if not non_ties:
            category = "all_ties"
        elif len(non_ties) < len(outcomes):
            category = "contains_tie"
        elif all(x == "improved" for x in non_ties):
            category = "all_swaps_improved"
        elif all(x == "worsened" for x in non_ties):
            category = "all_swaps_worsened"
        else:
            category = "mixed"
        category_counts[category] += 1
        deltas = [r["delta"] for r in rows]
        per_window.append({
            "episode_id": key[0],
            "annotation_file": key[1],
            "current_index": key[2],
            "num_swaps": len(rows),
            "outcomes": outcomes,
            "category": category,
            "mean_baseline_minus_swapped_mse": float(np.mean(deltas)),
            "median_baseline_minus_swapped_mse": float(np.median(deltas)),
        })

    all_deltas = np.asarray([float(p["baseline_minus_swapped_mse"]) for p in pairs], dtype=np.float64)
    pair_outcomes = {
        "improved": int(np.sum(all_deltas > args.tie_eps)),
        "worsened": int(np.sum(all_deltas < -args.tie_eps)),
        "ties": int(np.sum(np.abs(all_deltas) <= args.tie_eps)),
    }
    report = {
        "teacher_json": str(args.teacher_json),
        "feature_dir": str(args.feature_dir),
        "split": args.split,
        "join_key": ["episode_id", "annotation_file", "current_index"],
        "teacher_window_index_used_for_join": False,
        "pair_count": len(pairs),
        "unique_windows": len(grouped),
        "pair_outcomes": pair_outcomes,
        "window_consistency_counts": dict(category_counts),
        "mean_baseline_minus_swapped_mse": float(np.mean(all_deltas)),
        "median_baseline_minus_swapped_mse": float(np.median(all_deltas)),
        "mean_absolute_delta": float(np.mean(np.abs(all_deltas))),
        "pairwise_training_rows": len(preferred_features),
        "ties_excluded_from_pairwise_training": tie_count,
        "interpretation_note": (
            "Each pair is a contextual one-memory swap against its window's fixed anchor set. "
            "These are pairwise preferences, not independent candidate quality scores. "
            "Multiple swaps from one window are correlated."
        ),
        "windows": sorted(per_window, key=lambda x: (x["episode_id"], x["current_index"])),
    }

    args.output_dir.mkdir(parents=True, exist_ok=True)
    report_path = args.output_dir / "window_consistency.json"
    report_path.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    pair_path = args.output_dir / "teacher_pair_features.npz"
    pref = np.stack(preferred_features).astype(np.float32) if preferred_features else np.empty((0, 27), dtype=np.float32)
    less = np.stack(less_features).astype(np.float32) if less_features else np.empty((0, 27), dtype=np.float32)
    np.savez_compressed(pair_path, preferred_features=pref,
                        less_preferred_features=less, metadata_json=np.asarray(metadata))

    print(json.dumps({k: v for k, v in report.items() if k != "windows"}, indent=2))
    print(f"\nSaved per-window report: {report_path}")
    print(f"Saved pairwise feature data: {pair_path}")
    print("NOTE: This prepares pilot labels; it does not train or validate a retriever.")


if __name__ == "__main__":
    main()
