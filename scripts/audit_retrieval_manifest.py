#!/usr/bin/env python3
"""Audit Ctrl-World V3 retrieval manifests without loading latent tensors.

Checks JSONL validity, required fields, candidate/target index constraints,
window uniqueness, per-split episode counts, and train/validation episode overlap.
"""
from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path
from typing import Any


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    records = []
    with path.open("r", encoding="utf-8") as handle:
        for line_no, line in enumerate(handle, start=1):
            if not line.strip():
                continue
            try:
                item = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(f"{path}:{line_no}: invalid JSON: {exc}") from exc
            if not isinstance(item, dict):
                raise ValueError(f"{path}:{line_no}: each record must be an object")
            records.append(item)
    return records


def audit_split(
    split: str,
    records: list[dict[str, Any]],
    expected_candidates: int | None,
    expected_targets: int | None,
) -> dict[str, Any]:
    errors: list[str] = []
    episode_ids: set[str] = set()
    seen_windows: set[tuple[str, int]] = set()
    duplicate_windows = 0
    candidate_lengths = Counter()
    target_lengths = Counter()
    min_candidate_gap = None
    max_video_length = 0

    required = {
        "split", "episode_id", "annotation_file", "instruction",
        "video_length", "candidate_indices", "current_index",
        "target_indices", "latent_video_paths",
    }

    for row_idx, record in enumerate(records, start=1):
        missing = required - record.keys()
        if missing:
            errors.append(f"row {row_idx}: missing fields {sorted(missing)}")
            continue

        if record["split"] != split:
            errors.append(f"row {row_idx}: split field is {record['split']!r}")

        episode_id = str(record["episode_id"])
        episode_ids.add(episode_id)

        try:
            video_length = int(record["video_length"])
            current = int(record["current_index"])
            candidates = [int(x) for x in record["candidate_indices"]]
            targets = [int(x) for x in record["target_indices"]]
        except (TypeError, ValueError) as exc:
            errors.append(f"row {row_idx}: invalid index or length type: {exc}")
            continue

        candidate_lengths[len(candidates)] += 1
        target_lengths[len(targets)] += 1
        max_video_length = max(max_video_length, video_length)

        if expected_candidates is not None and len(candidates) != expected_candidates:
            errors.append(
                f"row {row_idx}: expected {expected_candidates} candidates, got {len(candidates)}"
            )
        if expected_targets is not None and len(targets) != expected_targets:
            errors.append(
                f"row {row_idx}: expected {expected_targets} targets, got {len(targets)}"
            )
        if not candidates:
            errors.append(f"row {row_idx}: empty candidate list")
        elif candidates[-1] >= current:
            errors.append(f"row {row_idx}: candidate is not strictly before current")
        if candidates != sorted(candidates):
            errors.append(f"row {row_idx}: candidates are not chronological")
        if len(candidates) != len(set(candidates)):
            errors.append(f"row {row_idx}: duplicate candidate indices")
        if targets != list(range(current, current + len(targets))):
            errors.append(f"row {row_idx}: targets do not form replay-aligned contiguous range")
        if targets and (targets[0] != current or targets[-1] >= video_length):
            errors.append(f"row {row_idx}: target indices outside valid range")
        if any(x < 0 or x >= video_length for x in candidates):
            errors.append(f"row {row_idx}: candidate index outside video range")
        if current < 0 or current >= video_length:
            errors.append(f"row {row_idx}: current index outside video range")
        if not str(record["instruction"]).strip():
            errors.append(f"row {row_idx}: empty instruction unexpectedly present")
        if len(record["latent_video_paths"]) != 3:
            errors.append(f"row {row_idx}: expected three latent paths")

        if candidates:
            gap = current - candidates[-1]
            min_candidate_gap = gap if min_candidate_gap is None else min(min_candidate_gap, gap)

        window_key = (episode_id, current)
        if window_key in seen_windows:
            duplicate_windows += 1
        seen_windows.add(window_key)

    return {
        "split": split,
        "windows": len(records),
        "unique_episodes": len(episode_ids),
        "duplicate_windows": duplicate_windows,
        "candidate_length_distribution": dict(candidate_lengths),
        "target_length_distribution": dict(target_lengths),
        "minimum_current_to_latest_candidate_gap": min_candidate_gap,
        "maximum_video_length": max_video_length,
        "errors": errors,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest-dir", type=Path,
                        default=Path("retrieval_data/manifests"))
    parser.add_argument("--candidate-count", type=int, default=24)
    parser.add_argument("--target-count", type=int, default=5)
    parser.add_argument("--output", type=Path, default=None,
                        help="Optional path to save audit report JSON.")
    args = parser.parse_args()

    train_path = args.manifest_dir / "train.jsonl"
    val_path = args.manifest_dir / "val.jsonl"
    if not train_path.is_file() or not val_path.is_file():
        raise FileNotFoundError("Expected train.jsonl and val.jsonl in manifest-dir")

    train = read_jsonl(train_path)
    val = read_jsonl(val_path)

    train_report = audit_split("train", train, args.candidate_count, args.target_count)
    val_report = audit_split("val", val, args.candidate_count, args.target_count)

    train_episodes = {str(r.get("episode_id")) for r in train}
    val_episodes = {str(r.get("episode_id")) for r in val}
    overlap = sorted(train_episodes & val_episodes)

    report = {
        "manifest_dir": str(args.manifest_dir.resolve()),
        "train": train_report,
        "val": val_report,
        "train_val_episode_overlap_count": len(overlap),
        "train_val_episode_overlap_examples": overlap[:20],
        "passed": (
            not train_report["errors"]
            and not val_report["errors"]
            and train_report["duplicate_windows"] == 0
            and val_report["duplicate_windows"] == 0
            and len(overlap) == 0
        ),
    }

    print(json.dumps(report, indent=2))
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
        print(f"\nSaved audit report: {args.output}")

    if not report["passed"]:
        raise SystemExit("AUDIT FAILED: inspect errors above")
    print("\nAUDIT PASSED")


if __name__ == "__main__":
    main()
