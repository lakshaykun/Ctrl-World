#!/usr/bin/env python3
"""Generate a small frozen-Ctrl-World teacher-label pilot for V3 memory retrieval.

The model checkpoint is never updated. For each manifest window, compare a
six-memory anchor set with controlled one-memory swaps using the same current
latent, action sequence, text, and initial diffusion noise. Lower latent MSE to
the five ground-truth target frames means the incoming candidate was preferred
in that particular memory context.
"""
from __future__ import annotations

import argparse
import json
import os
import random
import sys
from pathlib import Path
from typing import Any

import numpy as np
import torch
import einops

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from configs.world_model import wm_args
from inference.replay_dynamic_memory import agent
from models.pipeline_ctrl_world import CtrlWorldDiffusionPipeline


def parse_args():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--dataset-root", type=Path, default=Path("dataset_example/droid"))
    p.add_argument("--manifest", type=Path, default=Path("retrieval_data/manifests/train.jsonl"))
    p.add_argument("--output-dir", type=Path, default=Path("retrieval_data/teacher_pilot"))
    p.add_argument("--ckpt-path", type=Path, default=Path("checkpoints/ctrl-world/checkpoint-10000.pt"))
    p.add_argument("--svd-model-path", type=Path, default=Path("checkpoints/svd"))
    p.add_argument("--clip-model-path", type=Path, default=Path("checkpoints/clip"))
    p.add_argument("--dataset-meta-info-path", type=Path, default=Path("dataset_meta_info"))
    p.add_argument("--num-windows", type=int, default=4,
                   help="Number of deterministic manifest windows in this pilot")
    p.add_argument("--swaps-per-window", type=int, default=2,
                   help="Number of one-memory replacements compared with each anchor set")
    p.add_argument("--num-inference-steps", type=int, default=50)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--max-records", type=int, default=0,
                   help="Optional cap on manifest records scanned; 0 scans all")
    p.add_argument("--device", type=str, default="cuda")
    return p.parse_args()


def read_records(path: Path, max_records: int) -> list[dict[str, Any]]:
    if not path.is_file():
        raise FileNotFoundError(f"Manifest not found: {path}")
    rows = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                rows.append(json.loads(line))
                if max_records and len(rows) >= max_records:
                    break
    return rows


def load_latent_file(path: Path) -> torch.Tensor:
    if not path.is_file():
        raise FileNotFoundError(f"Latent file referenced by manifest is missing: {path}")
    obj = torch.load(path, map_location="cpu", weights_only=False)
    if isinstance(obj, dict):
        # Be explicit but tolerant of common serialization wrappers.
        for key in ("latent", "latents", "video_latent", "tensor"):
            if key in obj and torch.is_tensor(obj[key]):
                obj = obj[key]
                break
    if not torch.is_tensor(obj):
        raise TypeError(f"Expected a tensor (or tensor dictionary) in {path}; got {type(obj)}")
    obj = obj.detach().to(dtype=torch.float32, device="cpu")
    if obj.ndim != 4 or obj.shape[1] != 4:
        raise ValueError(f"Expected latent shape (T,4,H,W) in {path}; got {tuple(obj.shape)}")
    if not torch.isfinite(obj).all():
        raise ValueError(f"Non-finite latent values in {path}")
    return obj


def load_episode(record: dict[str, Any], dataset_root: Path):
    ann_path = dataset_root / record["annotation_file"]
    with ann_path.open("r", encoding="utf-8") as f:
        ann = json.load(f)
    states = np.asarray(ann["states"], dtype=np.float32)
    if states.ndim != 2 or states.shape[1] != 7:
        raise ValueError(f"Expected annotation states (T,7), got {states.shape}: {ann_path}")
    paths = record.get("latent_video_paths") or [x["latent_video_path"] for x in ann["latent_videos"]]
    if len(paths) != 3:
        raise ValueError(f"Expected three camera latent paths, got {len(paths)}: {ann_path}")
    cameras = [load_latent_file(dataset_root / p) for p in paths]
    lengths = [len(x) for x in cameras]
    if len(set(lengths)) != 1:
        raise ValueError(f"Camera latent lengths differ: {lengths} in {ann_path}")
    if lengths[0] != int(record["video_length"]):
        raise ValueError(
            f"Manifest video_length={record['video_length']} but latent length={lengths[0]} "
            f"for {ann_path}"
        )
    for cam in cameras:
        if tuple(cam.shape[1:]) != (4, 24, 40):
            raise ValueError(f"Expected per-camera latent (T,4,24,40), got {tuple(cam.shape)}")
    return states, cameras


def combine_camera_frames(cameras, indices, device, dtype):
    """Return (N,4,72,40), concatenating the three camera latents vertically."""
    frames = []
    for idx in indices:
        frames.append(torch.cat([cam[int(idx)] for cam in cameras], dim=1))
    return torch.stack(frames, dim=0).unsqueeze(0).to(device=device, dtype=dtype)


def make_memory_inputs(cameras, states, candidate_indices, selected_positions,
                       current_index, target_indices, worker, rng):
    candidate_indices = np.asarray(candidate_indices, dtype=np.int64)
    selected_positions = np.asarray(selected_positions, dtype=np.int64)
    selected_frame_indices = candidate_indices[selected_positions]
    history = combine_camera_frames(
        cameras, selected_frame_indices, worker.device, worker.dtype
    )
    # The pipeline expects image/current condition as (B,C,H,W).
    # combine_camera_frames returns (B,N,C,H,W), so remove N=1 here.
    current = combine_camera_frames(
        cameras, [current_index], worker.device, worker.dtype
    ).squeeze(1)
    if current.shape != (1, 4, 72, 40):
        raise ValueError(f"Expected current image condition (1,4,72,40), got {tuple(current.shape)}")
    future_states = states[np.asarray(target_indices, dtype=np.int64)]
    selected_states = states[selected_frame_indices]
    action_sequence = np.concatenate([selected_states, future_states], axis=0)
    if action_sequence.shape != (11, 7):
        raise ValueError(f"Expected action sequence (11,7), got {action_sequence.shape}")
    target = torch.stack(
        [cam[np.asarray(target_indices, dtype=np.int64)] for cam in cameras], dim=0
    ).to(device=worker.device, dtype=torch.float32)
    return history, current, action_sequence, target, selected_frame_indices


def infer_latents(worker, history, current, action_sequence, instruction,
                  fixed_noise, num_inference_steps):
    args = worker.args
    normalized = worker.normalize_bound(
        action_sequence, worker.state_p01, worker.state_p99,
        clip_min=-1, clip_max=1,
    )
    action_tensor = torch.as_tensor(normalized, device=worker.device, dtype=worker.dtype).unsqueeze(0)
    with torch.no_grad():
        if args.text_cond:
            text_tokens = worker.model.action_encoder(
                action_tensor, instruction, worker.model.tokenizer, worker.model.text_encoder
            )
        else:
            text_tokens = worker.model.action_encoder(action_tensor)
        _, predicted = CtrlWorldDiffusionPipeline.__call__(
            worker.model.pipeline,
            image=current,
            text=text_tokens,
            width=args.width,
            height=int(args.height * 3),
            num_frames=args.num_frames,
            history=history,
            num_inference_steps=num_inference_steps,
            decode_chunk_size=args.decode_chunk_size,
            max_guidance_scale=args.guidance_scale,
            fps=args.fps,
            motion_bucket_id=args.motion_bucket_id,
            mask=None,
            output_type="latent",
            return_dict=False,
            frame_level_cond=True,
            latents=fixed_noise,
        )
    # Pipeline output is (B,5,4,72,40); split vertical camera packing.
    predicted = einops.rearrange(
        predicted, "b f c (m h) (n w) -> (b m n) f c h w", m=3, n=1
    )
    return predicted.float()


def latent_mse(predicted: torch.Tensor, target: torch.Tensor) -> float:
    if predicted.shape != target.shape:
        raise ValueError(f"Prediction/target shape mismatch: {predicted.shape} vs {target.shape}")
    return float(torch.mean((predicted - target) ** 2).item())


def main():
    args_cli = parse_args()
    if not torch.cuda.is_available() and args_cli.device.startswith("cuda"):
        raise RuntimeError("CUDA was requested but torch.cuda.is_available() is False")
    if args_cli.num_windows <= 0 or args_cli.swaps_per_window <= 0:
        raise ValueError("num-windows and swaps-per-window must be positive")

    random.seed(args_cli.seed)
    np.random.seed(args_cli.seed)
    torch.manual_seed(args_cli.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args_cli.seed)

    dataset_root = args_cli.dataset_root.resolve()
    records = read_records(args_cli.manifest, args_cli.max_records)
    eligible = [r for r in records if str(r.get("instruction", "")).strip()]
    if len(eligible) < args_cli.num_windows:
        raise ValueError(
            f"Requested {args_cli.num_windows} windows, but manifest contains only "
            f"{len(eligible)} non-empty-instruction records"
        )
    # Deterministic, spread-out selection rather than taking adjacent windows.
    chosen_indices = np.linspace(0, len(eligible) - 1, args_cli.num_windows).round().astype(int)
    chosen = [eligible[i] for i in chosen_indices]

    wm = wm_args(task_type="replay", dataset_names="droid", dataset_root_path=str(dataset_root.parent))
    wm.ckpt_path = str(args_cli.ckpt_path)
    wm.val_model_path = str(args_cli.ckpt_path)
    wm.svd_model_path = str(args_cli.svd_model_path)
    wm.clip_model_path = str(args_cli.clip_model_path)
    wm.dataset_meta_info_path = str(args_cli.dataset_meta_info_path)
    wm.data_stat_path = str(args_cli.dataset_meta_info_path / "droid" / "stat.json")
    wm.num_inference_steps = args_cli.num_inference_steps
    wm.device = args_cli.device
    worker = agent(wm)
    if str(worker.device).startswith("cpu") and args_cli.device.startswith("cuda"):
        raise RuntimeError("Accelerate placed the model on CPU although CUDA was requested")

    output_dir = args_cli.output_dir
    output_dir.mkdir(parents=True, exist_ok=True)
    pair_rows = []
    window_rows = []
    rng = np.random.default_rng(args_cli.seed)

    print(f"Selected {len(chosen)} windows from {args_cli.manifest}")
    print(f"Checkpoint: {args_cli.ckpt_path}")
    print(f"Inference steps: {args_cli.num_inference_steps}; swaps/window: {args_cli.swaps_per_window}")

    for wi, record in enumerate(chosen):
        print(f"\n[{wi + 1}/{len(chosen)}] episode={record['episode_id']} current={record['current_index']}", flush=True)
        states, cameras = load_episode(record, dataset_root)
        candidates = np.asarray(record["candidate_indices"], dtype=np.int64)
        if candidates.shape != (24,):
            raise ValueError(f"Expected 24 candidate frame indices, got {candidates.shape}")
        # Six approximately evenly spaced historical memories form a neutral anchor.
        anchor_positions = np.linspace(0, 23, 6).round().astype(np.int64)
        anchor_history, current, anchor_actions, target, anchor_frames = make_memory_inputs(
            cameras, states, candidates, anchor_positions,
            int(record["current_index"]), record["target_indices"], worker, rng,
        )
        # Pipeline latent layout: (B, frames, channels, latent_height, latent_width).
        # One identical initial noise tensor is reused for baseline and every swap.
        noise_shape = (1, int(wm.num_frames), 4, int(wm.height * 3 // 8), int(wm.width // 8))
        noise_gen = torch.Generator(device=worker.device).manual_seed(args_cli.seed + wi)
        fixed_noise = torch.randn(
            noise_shape, generator=noise_gen, device=worker.device, dtype=worker.dtype
        )

        baseline_pred = infer_latents(
            worker, anchor_history, current, anchor_actions,
            record["instruction"], fixed_noise, args_cli.num_inference_steps,
        )
        baseline_error = latent_mse(baseline_pred, target)
        print(f"  baseline latent MSE: {baseline_error:.8f}", flush=True)

        selected_pos_set = set(anchor_positions.tolist())
        available_positions = np.asarray([i for i in range(24) if i not in selected_pos_set], dtype=np.int64)
        incoming_positions = rng.choice(
            available_positions,
            size=min(args_cli.swaps_per_window, len(available_positions)),
            replace=False,
        )
        outgoing_slots = rng.choice(np.arange(6), size=len(incoming_positions), replace=False)

        for si, (incoming_pos, outgoing_slot) in enumerate(zip(incoming_positions, outgoing_slots)):
            swapped_positions = anchor_positions.copy()
            outgoing_pos = int(swapped_positions[outgoing_slot])
            swapped_positions[outgoing_slot] = int(incoming_pos)
            swapped_positions.sort()  # keep memory ordering oldest-to-newest
            history, _, actions, _, selected_frames = make_memory_inputs(
                cameras, states, candidates, swapped_positions,
                int(record["current_index"]), record["target_indices"], worker, rng,
            )
            swapped_pred = infer_latents(
                worker, history, current, actions,
                record["instruction"], fixed_noise, args_cli.num_inference_steps,
            )
            swapped_error = latent_mse(swapped_pred, target)
            improvement = baseline_error - swapped_error
            row = {
                "window_index": wi,
                "episode_id": str(record["episode_id"]),
                "annotation_file": record["annotation_file"],
                "instruction": record["instruction"],
                "current_index": int(record["current_index"]),
                "target_indices": [int(x) for x in record["target_indices"]],
                "anchor_candidate_positions": [int(x) for x in anchor_positions],
                "anchor_memory_frame_indices": [int(x) for x in anchor_frames],
                "swapped_candidate_positions": [int(x) for x in swapped_positions],
                "swapped_memory_frame_indices": [int(x) for x in selected_frames],
                "incoming_candidate_position": int(incoming_pos),
                "incoming_candidate_frame_index": int(candidates[incoming_pos]),
                "outgoing_candidate_position": outgoing_pos,
                "outgoing_candidate_frame_index": int(candidates[outgoing_pos]),
                "baseline_latent_mse": baseline_error,
                "swapped_latent_mse": swapped_error,
                "baseline_minus_swapped_mse": improvement,
                "preferred_candidate_position": int(incoming_pos if improvement > 0 else outgoing_pos),
                "less_preferred_candidate_position": int(outgoing_pos if improvement > 0 else incoming_pos),
                "tie": bool(abs(improvement) < 1e-8),
            }
            pair_rows.append(row)
            print(
                f"  swap {si + 1}: in={int(candidates[incoming_pos])} "
                f"out={int(candidates[outgoing_pos])} MSE={swapped_error:.8f} "
                f"delta(base-swap)={improvement:+.8f}", flush=True,
            )
        window_rows.append({
            "window_index": wi,
            "episode_id": str(record["episode_id"]),
            "current_index": int(record["current_index"]),
            "baseline_latent_mse": baseline_error,
            "num_swaps": int(len(incoming_positions)),
        })

    result = {
        "method": "frozen_ctrl_world_contextual_one_memory_swap",
        "checkpoint": str(args_cli.ckpt_path),
        "manifest": str(args_cli.manifest),
        "seed": args_cli.seed,
        "num_inference_steps": args_cli.num_inference_steps,
        "num_windows": len(chosen),
        "swaps_per_window_requested": args_cli.swaps_per_window,
        "pair_count": len(pair_rows),
        "error_metric": "mean_squared_error_in_latent_space_over_3_cameras_5_target_frames",
        "interpretation": "Positive baseline_minus_swapped_mse means the incoming candidate improved prediction in this anchor-memory context.",
        "important_scope_note": "Historical candidates and targets are ground-truth precomputed latents. This offline pilot isolates memory selection and is not yet the autoregressive rollout setting.",
        "windows": window_rows,
        "pairs": pair_rows,
    }
    out_path = output_dir / "teacher_pairs_pilot.json"
    tmp_path = out_path.with_suffix(".json.tmp")
    with tmp_path.open("w", encoding="utf-8") as f:
        json.dump(result, f, indent=2, ensure_ascii=False)
    os.replace(tmp_path, out_path)
    print(f"\nSaved {len(pair_rows)} contextual pair labels to: {out_path}")
    if pair_rows:
        improved = sum(1 for x in pair_rows if x["baseline_minus_swapped_mse"] > 1e-8)
        worsened = sum(1 for x in pair_rows if x["baseline_minus_swapped_mse"] < -1e-8)
        ties = len(pair_rows) - improved - worsened
        print(f"Swap improved over anchor: {improved}; worsened: {worsened}; ties: {ties}")
        print("Positive baseline-minus-swapped MSE prefers the incoming candidate over the outgoing one.")


if __name__ == "__main__":
    main()
