#!/usr/bin/env python3
"""Build deterministic replay-aligned windows for Ctrl-World V3 retrieval.

CPU-only: reads annotation JSON and optionally checks latent-file paths.
No world-model checkpoint or GPU is loaded.

Each record contains:
  * candidate_indices: 24 frames strictly before current_index
  * current_index: kept separate as the current-frame condition
  * target_indices: five replay frames beginning at current_index

The target convention mirrors scripts/rollout_replay_traj.py, which evaluates
five-frame segments beginning at start_id. Do not change it independently of
the rollout/evaluation protocol.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Build train/val JSONL manifests for Ctrl-World V3 retrieval."
    )
    parser.add_argument("--dataset-root", type=Path,
                        default=Path("dataset_example/droid"))
    parser.add_argument("--output-dir", type=Path,
                        default=Path("retrieval_data/manifests"))
    parser.add_argument("--candidate-count", type=int, default=24)
    parser.add_argument("--target-count", type=int, default=5)
    parser.add_argument("--window-stride", type=int, default=4)
    parser.add_argument("--min-history", type=int, default=24)
    parser.add_argument(
        "--include-empty-instructions", action="store_true",
        help="Include empty instructions; default excludes them for the first text-conditioned pilot.",
    )
    parser.add_argument(
        "--check-latent-files", action="store_true",
        help="Check that every latent file referenced by an annotation exists.",
    )
    parser.add_argument(
        "--max-episodes", type=int, default=0,
        help="Optional per-split episode limit for a smoke test; 0 means all.",
    )
    return parser.parse_args()


def load_annotation(path: Path) -> dict[str, Any]:
    with path.open("r", encoding="utf-8") as handle:
        annotation = json.load(handle)
    if not isinstance(annotation, dict):
        raise ValueError("annotation root must be a JSON object")
    return annotation


def get_instruction(annotation: dict[str, Any]) -> str:
    texts = annotation.get("texts", [])
    if isinstance(texts, list) and texts:
        return str(texts[0]).strip()
    if isinstance(texts, str):
        return texts.strip()
    return ""


def get_latent_paths(annotation: dict[str, Any]) -> list[str]:
    paths = []
    for item in annotation.get("latent_videos", []):
        if isinstance(item, dict) and item.get("latent_video_path"):
            paths.append(str(item["latent_video_path"]))
    return paths


def validate_annotation(annotation: dict[str, Any]) -> list[str]:
    errors = []
    try:
        video_length = int(annotation["video_length"])
    except (KeyError, TypeError, ValueError):
        return ["missing_or_invalid_video_length"]

    states = annotation.get("states")
    joints = annotation.get("joints")
    if not isinstance(states, list):
        errors.append("missing_states_list")
    elif len(states) != video_length:
        errors.append(f"states_length_{len(states)}_!=_video_length_{video_length}")

    if not isinstance(joints, list):
        errors.append("missing_joints_list")
    elif len(joints) != video_length:
        errors.append(f"joints_length_{len(joints)}_!=_video_length_{video_length}")

    latent_videos = annotation.get("latent_videos")
    if not isinstance(latent_videos, list) or len(latent_videos) != 3:
        errors.append("expected_three_latent_videos")
    elif len(get_latent_paths(annotation)) != 3:
        errors.append("missing_latent_video_path")
    return errors


def build_split(
    split: str,
    dataset_root: Path,
    candidate_count: int,
    target_count: int,
    window_stride: int,
    min_history: int,
    include_empty: bool,
    check_latents: bool,
    max_episodes: int,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    annotation_dir = dataset_root / "annotation" / split
    files = sorted(annotation_dir.glob("*.json"), key=lambda p: p.stem)
    if not files:
        raise FileNotFoundError(f"No annotation JSON files found in {annotation_dir}")
    if max_episodes > 0:
        files = files[:max_episodes]

    records: list[dict[str, Any]] = []
    stats: dict[str, Any] = {
        "split": split,
        "episodes_seen": 0,
        "episodes_valid": 0,
        "episodes_skipped_invalid": 0,
        "episodes_skipped_empty_instruction": 0,
        "empty_instruction_episodes": 0,
        "episodes_missing_latents": 0,
        "windows_written": 0,
        "errors": [],
    }

    for annotation_path in files:
        stats["episodes_seen"] += 1
        try:
            annotation = load_annotation(annotation_path)
            errors = validate_annotation(annotation)
            if errors:
                stats["episodes_skipped_invalid"] += 1
                stats["errors"].append({
                    "annotation": str(annotation_path),
                    "errors": errors,
                })
                continue

            instruction = get_instruction(annotation)
            if not instruction:
                stats["empty_instruction_episodes"] += 1
                if not include_empty:
                    stats["episodes_skipped_empty_instruction"] += 1
                    continue

            paths = get_latent_paths(annotation)
            if check_latents:
                missing = [
                    relative_path for relative_path in paths
                    if not (dataset_root / relative_path).is_file()
                ]
                if missing:
                    stats["episodes_missing_latents"] += 1
                    stats["episodes_skipped_invalid"] += 1
                    stats["errors"].append({
                        "annotation": str(annotation_path),
                        "missing_latent_files": missing,
                    })
                    continue

            video_length = int(annotation["video_length"])
            episode_id = annotation.get("episode_id", annotation_path.stem)
            stats["episodes_valid"] += 1

            first_current = max(candidate_count, min_history)
            last_current = video_length - target_count
            for current_index in range(
                first_current, last_current + 1, window_stride
            ):
                candidate_indices = list(
                    range(current_index - candidate_count, current_index)
                )
                target_indices = list(
                    range(current_index, current_index + target_count)
                )
                assert len(candidate_indices) == candidate_count
                assert candidate_indices[-1] < current_index
                assert target_indices[0] == current_index
                assert target_indices[-1] < video_length

                records.append({
                    "split": split,
                    "episode_id": episode_id,
                    "annotation_file": str(annotation_path.relative_to(dataset_root)),
                    "instruction": instruction,
                    "video_length": video_length,
                    "candidate_indices": candidate_indices,
                    "current_index": current_index,
                    "target_indices": target_indices,
                    "latent_video_paths": paths,
                })

        except Exception as exc:
            stats["episodes_skipped_invalid"] += 1
            stats["errors"].append({
                "annotation": str(annotation_path),
                "errors": [f"exception: {type(exc).__name__}: {exc}"],
            })

    stats["windows_written"] = len(records)
    return records, stats


def write_jsonl(path: Path, records: list[dict[str, Any]]) -> None:
    with path.open("w", encoding="utf-8") as handle:
        for record in records:
            handle.write(json.dumps(record, ensure_ascii=False) + "\n")


def main() -> None:
    args = parse_args()
    if args.candidate_count <= 0 or args.target_count <= 0:
        raise ValueError("candidate-count and target-count must be positive")
    if args.window_stride <= 0:
        raise ValueError("window-stride must be positive")
    if args.min_history < args.candidate_count:
        raise ValueError("min-history must be >= candidate-count")

    dataset_root = args.dataset_root.resolve()
    if not dataset_root.is_dir():
        raise FileNotFoundError(f"Dataset root does not exist: {dataset_root}")
    args.output_dir.mkdir(parents=True, exist_ok=True)

    summary: dict[str, Any] = {
        "dataset_root": str(dataset_root),
        "configuration": {
            "candidate_count": args.candidate_count,
            "target_count": args.target_count,
            "window_stride": args.window_stride,
            "min_history": args.min_history,
            "include_empty_instructions": args.include_empty_instructions,
            "check_latent_files": args.check_latent_files,
            "max_episodes_per_split": args.max_episodes,
            "target_convention": "current_index through current_index + target_count - 1",
        },
        "splits": {},
    }

    for split in ("train", "val"):
        records, stats = build_split(
            split=split,
            dataset_root=dataset_root,
            candidate_count=args.candidate_count,
            target_count=args.target_count,
            window_stride=args.window_stride,
            min_history=args.min_history,
            include_empty=args.include_empty_instructions,
            check_latents=args.check_latent_files,
            max_episodes=args.max_episodes,
        )
        manifest_path = args.output_dir / f"{split}.jsonl"
        write_jsonl(manifest_path, records)
        stats["manifest_path"] = str(manifest_path)
        summary["splits"][split] = stats
        print(
            f"[{split}] episodes={stats['episodes_seen']} "
            f"valid={stats['episodes_valid']} "
            f"windows={stats['windows_written']} "
            f"empty_skipped={stats['episodes_skipped_empty_instruction']} "
            f"invalid_skipped={stats['episodes_skipped_invalid']}"
        )

    summary_path = args.output_dir / "summary.json"
    with summary_path.open("w", encoding="utf-8") as handle:
        json.dump(summary, handle, indent=2, ensure_ascii=False)
    print(f"\nWrote manifests and summary to: {args.output_dir}")
    print(f"Summary: {summary_path}")


if __name__ == "__main__":
    main()
