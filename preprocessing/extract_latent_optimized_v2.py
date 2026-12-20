#!/usr/bin/env python3

import argparse
import json
import os
import time
from pathlib import Path

import mediapy
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F

from accelerate import Accelerator
from diffusers.models import AutoencoderKLTemporalDecoder
from tqdm.auto import tqdm
from torch.utils.data import Dataset


def format_bytes(num_bytes):
    value = float(num_bytes)

    for unit in ("B", "KB", "MB", "GB", "TB"):
        if value < 1024 or unit == "TB":
            return f"{value:.2f} {unit}"
        value /= 1024

    return f"{value:.2f} TB"


def directory_size(path):
    total = 0
    path = Path(path)

    if not path.exists():
        return total

    for file_path in path.rglob("*"):
        if file_path.is_file():
            try:
                total += file_path.stat().st_size
            except OSError:
                pass

    return total


def atomic_save_json(data, destination):
    destination = Path(destination)
    destination.parent.mkdir(parents=True, exist_ok=True)

    temp_path = destination.with_name(
        destination.stem + ".tmp" + destination.suffix
    )

    try:
        with open(temp_path, "w") as f:
            json.dump(data, f)
            f.flush()
            os.fsync(f.fileno())

        os.replace(temp_path, destination)

    finally:
        if temp_path.exists():
            temp_path.unlink()


def atomic_save_torch(data, destination):
    destination = Path(destination)
    destination.parent.mkdir(parents=True, exist_ok=True)

    temp_path = destination.with_name(
        destination.stem + ".tmp" + destination.suffix
    )

    try:
        torch.save(data, temp_path)

        if not temp_path.exists() or temp_path.stat().st_size == 0:
            raise IOError(f"Empty temporary latent file: {temp_path}")

        os.replace(temp_path, destination)

    finally:
        if temp_path.exists():
            temp_path.unlink()


class EncodeLatentDataset(Dataset):

    def __init__(
        self,
        old_path,
        new_path,
        svd_path,
        device,
        size=(192, 320),
        rgb_skip=3,
        split="all",
        batch_size=128,
        precision="fp16",
    ):

        self.old_path = Path(old_path)
        self.new_path = Path(new_path)
        self.size = size
        self.skip = rgb_skip
        self.device = device
        self.batch_size = batch_size
        self.precision = precision

        print(f"Loading SVD VAE from: {svd_path}", flush=True)

        self.vae = AutoencoderKLTemporalDecoder.from_pretrained(
            svd_path,
            subfolder="vae",
        )

        if device.type == "cuda":
            if precision == "fp16":
                self.vae = self.vae.to(dtype=torch.float16)
            elif precision == "bf16":
                self.vae = self.vae.to(dtype=torch.bfloat16)

        self.vae = self.vae.to(device)
        self.vae.eval()
        self.vae.requires_grad_(False)

        if device.type == "cuda":
            self.vae.to(memory_format=torch.channels_last)

        meta_file = self.old_path / "meta" / "episodes.jsonl"

        if not meta_file.is_file():
            raise FileNotFoundError(
                f"Missing DROID episode metadata: {meta_file}"
            )

        with open(meta_file, "r") as f:
            self.data = [
                json.loads(line)
                for line in f
                if line.strip()
            ]

        if split not in ("all", "train", "val"):
            raise ValueError(f"Invalid split: {split}")

        if split == "val":
            self.data = [
                x for x in self.data
                if int(x["episode_index"]) % 100 == 99
            ]

        elif split == "train":
            self.data = [
                x for x in self.data
                if int(x["episode_index"]) % 100 != 99
            ]

        self.split = split

        print(
            f"Selected {len(self.data):,} episodes for split={split}",
            flush=True,
        )

    def __len__(self):
        return len(self.data)

    def get_episode_paths(self, traj_id, data_type):

        root = self.new_path

        annotation = (
            root
            / "annotation"
            / data_type
            / f"{traj_id}.json"
        )

        videos = [
            root
            / "videos"
            / data_type
            / str(traj_id)
            / f"{i}.mp4"
            for i in range(3)
        ]

        latents = [
            root
            / "latent_videos"
            / data_type
            / str(traj_id)
            / f"{i}.pt"
            for i in range(3)
        ]

        return annotation, videos, latents

    @staticmethod
    def is_valid_file(path):
        try:
            return path.is_file() and path.stat().st_size > 0
        except OSError:
            return False

    def episode_complete(self, traj_id, data_type):

        annotation, videos, latents = self.get_episode_paths(
            traj_id,
            data_type,
        )

        return (
            self.is_valid_file(annotation)
            and all(self.is_valid_file(p) for p in videos)
            and all(self.is_valid_file(p) for p in latents)
        )

    def is_episode_complete_by_id(self, idx):

        traj_id = int(self.data[idx]["episode_index"])

        data_type = (
            "val"
            if traj_id % 100 == 99
            else "train"
        )

        return self.episode_complete(traj_id, data_type)

    def encode_frames(self, frames):

        encoded = []

        for start in range(0, len(frames), self.batch_size):

            batch = frames[start:start + self.batch_size]

            batch = batch.to(
                self.device,
                non_blocking=True,
            )

            if self.device.type == "cuda":
                batch = batch.contiguous(
                    memory_format=torch.channels_last
                )

            with torch.inference_mode():

                if self.device.type == "cuda":

                    use_autocast = self.precision in ("fp16", "bf16")

                    autocast_dtype = (
                        torch.float16
                        if self.precision == "fp16"
                        else torch.bfloat16
                    )

                    with torch.autocast(
                        device_type="cuda",
                        dtype=autocast_dtype,
                        enabled=use_autocast,
                    ):
                        latent = self.vae.encode(
                            batch
                        ).latent_dist.sample()

                else:
                    latent = self.vae.encode(
                        batch
                    ).latent_dist.sample()

                latent = latent.mul(
                    self.vae.config.scaling_factor
                )

            encoded.append(latent.cpu())

            del batch, latent

        if not encoded:
            raise RuntimeError("No latent batches generated")

        return torch.cat(encoded, dim=0)

    def process_camera(
        self,
        video_path,
        camera_id,
        traj_id,
        data_type,
    ):

        _, video_paths, latent_paths = self.get_episode_paths(
            traj_id,
            data_type,
        )

        final_video = video_paths[camera_id]
        final_latent = latent_paths[camera_id]

        video_exists = self.is_valid_file(final_video)
        latent_exists = self.is_valid_file(final_latent)

        if video_exists and latent_exists:
            return None

        if not video_path.is_file():
            raise FileNotFoundError(video_path)

        video = mediapy.read_video(str(video_path))

        frames = torch.as_tensor(video)

        frames = frames.permute(0, 3, 1, 2).float()
        frames.div_(255.0)
        frames.mul_(2.0).sub_(1.0)

        frames = frames[::self.skip]

        if len(frames) == 0:
            raise ValueError(
                f"No frames after rgb_skip={self.skip}: {video_path}"
            )

        frames = F.interpolate(
            frames,
            size=self.size,
            mode="bilinear",
            align_corners=False,
        )

        frame_count = len(frames)

        if not video_exists:

            resized_video = (
                ((frames / 2.0 + 0.5).clamp(0, 1) * 255)
                .permute(0, 2, 3, 1)
                .cpu()
                .numpy()
                .astype(np.uint8)
            )

            final_video.parent.mkdir(
                parents=True,
                exist_ok=True,
            )

            temp_video = final_video.with_name(
                f".{camera_id}.tmp.mp4"
            )

            try:

                mediapy.write_video(
                    str(temp_video),
                    resized_video,
                    fps=5,
                )

                if (
                    not temp_video.is_file()
                    or temp_video.stat().st_size == 0
                ):
                    raise IOError(
                        f"Failed writing video: {temp_video}"
                    )

                os.replace(
                    temp_video,
                    final_video,
                )

            finally:
                if temp_video.exists():
                    temp_video.unlink()

            del resized_video

        if not latent_exists:

            latent = self.encode_frames(frames)

            atomic_save_torch(
                latent,
                final_latent,
            )

            del latent

        del frames, video

        return frame_count

    def __getitem__(self, idx):

        traj_data = self.data[idx]
        traj_id = int(traj_data["episode_index"])

        data_type = (
            "val"
            if traj_id % 100 == 99
            else "train"
        )

        if self.episode_complete(traj_id, data_type):

            return {
                "status": "skipped",
                "episode_id": traj_id,
            }

        try:

            instruction = traj_data["tasks"][0]
            chunk_id = traj_id // 1000

            parquet_path = (
                self.old_path
                / "data"
                / f"chunk-{chunk_id:03d}"
                / f"episode_{traj_id:06d}.parquet"
            )

            df = pd.read_parquet(parquet_path)

            columns = [
                "observation.state.cartesian_position",
                "observation.state.joint_position",
                "observation.state.gripper_position",
                "action.cartesian_position",
                "action.joint_position",
                "action.gripper_position",
                "action.joint_velocity",
            ]

            traj_info = {
                key: [
                    v.tolist() if hasattr(v, "tolist") else v
                    for v in df[key]
                ]
                for key in columns
            }

            traj_info["success"] = (
                df["is_episode_successful"].iloc[0]
            )

            camera_names = [
                "observation.images.exterior_1_left",
                "observation.images.exterior_2_left",
                "observation.images.wrist_left",
            ]

            video_paths = [
                self.old_path
                / "videos"
                / f"chunk-{chunk_id:03d}"
                / camera
                / f"episode_{traj_id:06d}.mp4"
                for camera in camera_names
            ]

            frame_counts = []

            for camera_id, video_path in enumerate(video_paths):

                frame_count = self.process_camera(
                    video_path,
                    camera_id,
                    traj_id,
                    data_type,
                )

                if frame_count is not None:
                    frame_counts.append(frame_count)

            if not frame_counts:

                _, _, latent_paths = self.get_episode_paths(
                    traj_id,
                    data_type,
                )

                latent = torch.load(
                    latent_paths[0],
                    map_location="cpu",
                    weights_only=True,
                )

                last_frame_count = len(latent)

                del latent

            else:

                last_frame_count = frame_counts[0]

                if any(
                    count != last_frame_count
                    for count in frame_counts
                ):
                    raise ValueError(
                        f"Camera frame-count mismatch: {frame_counts}"
                    )

            pose = np.asarray(
                traj_info[
                    "observation.state.cartesian_position"
                ],
                dtype=np.float32,
            )

            gripper = np.asarray(
                traj_info[
                    "observation.state.gripper_position"
                ],
                dtype=np.float32,
            ).reshape(-1, 1)

            states = np.concatenate(
                (pose, gripper),
                axis=-1,
            )[::self.skip]

            joint_position = np.asarray(
                traj_info[
                    "observation.state.joint_position"
                ],
                dtype=np.float32,
            )

            joints = np.concatenate(
                (joint_position, gripper),
                axis=-1,
            )[::self.skip]

            if len(states) != last_frame_count:
                raise ValueError(
                    f"State/video length mismatch for episode {traj_id}: "
                    f"states={len(states)}, video={last_frame_count}"
                )

            if len(joints) != last_frame_count:
                raise ValueError(
                    f"Joint/video length mismatch for episode {traj_id}: "
                    f"joints={len(joints)}, video={last_frame_count}"
                )

            if joints.shape[1] != 8:
                raise ValueError(
                    f"Expected 8D joints for episode {traj_id}, "
                    f"got shape {joints.shape}"
                )

            states = states.tolist()
            joints = joints.tolist()

            info = {
                "texts": [instruction],
                "episode_id": traj_id,
                "success": int(traj_info["success"]),
                "video_length": last_frame_count,
                "state_length": len(states),
                "raw_length": len(
                    traj_info[
                        "observation.state.cartesian_position"
                    ]
                ),

                "videos": [
                    {
                        "video_path":
                        f"videos/{data_type}/{traj_id}/{i}.mp4"
                    }
                    for i in range(3)
                ],

                "latent_videos": [
                    {
                        "latent_video_path":
                        f"latent_videos/{data_type}/{traj_id}/{i}.pt"
                    }
                    for i in range(3)
                ],

                "states": states,
                "joints": joints,
            }

            for key in columns:
                info[key] = traj_info[key]

            annotation_path, _, _ = self.get_episode_paths(
                traj_id,
                data_type,
            )

            atomic_save_json(
                info,
                annotation_path,
            )

            return {
                "status": "processed",
                "episode_id": traj_id,
            }

        except Exception as exc:

            return {
                "status": "failed",
                "episode_id": traj_id,
                "error": repr(exc),
            }


def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--droid_hf_path",
        type=str,
        default="/cephfs/shared/droid_hf/droid_1.0.1",
    )

    parser.add_argument(
        "--droid_output_path",
        type=str,
        default="dataset_example/droid_subset",
    )

    parser.add_argument(
        "--svd_path",
        type=str,
        default="/cephfs/shared/llm/stable-video-diffusion-img2vid",
    )

    parser.add_argument(
        "--debug",
        action="store_true",
    )

    parser.add_argument(
        "--split",
        choices=["all", "train", "val"],
        default="all",
    )

    parser.add_argument(
        "--log_every",
        type=int,
        default=25,
    )

    parser.add_argument(
        "--batch_size",
        type=int,
        default=128,
        help="VAE frame batch size",
    )

    parser.add_argument(
        "--precision",
        choices=["fp16", "bf16", "fp32"],
        default="fp16",
    )

    args = parser.parse_args()

    accelerator = Accelerator()

    if accelerator.num_processes > 1:
        raise RuntimeError(
            "This script currently runs in single-process mode. "
            "Run with --num_processes 1."
        )

    if torch.cuda.is_available():

        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
        torch.backends.cudnn.benchmark = True

    dataset = EncodeLatentDataset(
        args.droid_hf_path,
        args.droid_output_path,
        args.svd_path,
        accelerator.device,
        size=(192, 320),
        rgb_skip=3,
        split=args.split,
        batch_size=args.batch_size,
        precision=args.precision,
    )

    if args.debug:

        indices = list(range(min(len(dataset), 5)))

    else:

        print(
            "Scanning output directory for completed episodes...",
            flush=True,
        )

        indices = [
            idx
            for idx in range(len(dataset))
            if not dataset.is_episode_complete_by_id(idx)
        ]

    total = len(indices)

    print(
        f"Remaining incomplete episodes: {total:,}",
        flush=True,
    )

    output_root = Path(args.droid_output_path)
    output_root.mkdir(parents=True, exist_ok=True)

    error_log = (
        output_root
        / f"latent_extraction_errors_{args.split}.jsonl"
    )

    counts = {
        "processed": 0,
        "skipped": 0,
        "failed": 0,
    }

    start_time = time.time()
    start_bytes = directory_size(output_root)

    print(f"Device: {accelerator.device}", flush=True)

    if torch.cuda.is_available():

        print(
            f"GPU: {torch.cuda.get_device_name()}\n"
            f"CUDA memory allocated: "
            f"{format_bytes(torch.cuda.memory_allocated())}\n"
            f"CUDA memory reserved: "
            f"{format_bytes(torch.cuda.memory_reserved())}",
            flush=True,
        )

    print(
        f"Existing output size: {format_bytes(start_bytes)}",
        flush=True,
    )

    print(
        f"Batch size: {args.batch_size}",
        flush=True,
    )

    print(
        f"Precision: {args.precision}",
        flush=True,
    )

    print(
        f"Failure log: {error_log}",
        flush=True,
    )

    progress = tqdm(
        range(total),
        total=total,
        desc="Extracting latents",
        unit="episode",
    )

    with open(error_log, "a", buffering=1) as errors:

        for position in progress:

            idx = indices[position]

            result = dataset[idx]
            status = result["status"]

            counts[status] += 1

            if status == "failed":
                errors.write(
                    json.dumps(result) + "\n"
                )

            completed = position + 1
            elapsed = time.time() - start_time

            rate = (
                completed / elapsed
                if elapsed > 0
                else 0.0
            )

            remaining = (
                (total - completed) / rate
                if rate > 0
                else 0.0
            )

            progress.set_postfix({
                "new": counts["processed"],
                "skip": counts["skipped"],
                "fail": counts["failed"],
                "ep/min": f"{rate * 60:.2f}",
                "ETA": time.strftime(
                    "%H:%M:%S",
                    time.gmtime(remaining),
                ),
            })

            if (
                args.log_every > 0
                and completed % args.log_every == 0
            ):

                tqdm.write(
                    f"[{completed}/{total}] "
                    f"processed={counts['processed']} "
                    f"skipped={counts['skipped']} "
                    f"failed={counts['failed']} "
                    f"elapsed={time.strftime('%H:%M:%S', time.gmtime(elapsed))}"
                )

    elapsed = time.time() - start_time
    final_bytes = directory_size(output_root)

    print("\n=== LATENT EXTRACTION SUMMARY ===")
    print(f"Split: {args.split}")
    print(f"Total attempted: {total:,}")
    print(f"Newly processed: {counts['processed']:,}")
    print(f"Already complete: {counts['skipped']:,}")
    print(f"Failed: {counts['failed']:,}")
    print(
        f"Elapsed: "
        f"{time.strftime('%H:%M:%S', time.gmtime(elapsed))}"
    )

    if elapsed > 0:
        print(
            f"Average speed: "
            f"{total / elapsed * 60:.2f} episodes/min"
        )

    print(
        f"Output directory size: {format_bytes(final_bytes)}"
    )

    print(
        f"New output written: "
        f"{format_bytes(max(0, final_bytes - start_bytes))}"
    )

    print(f"Failure details: {error_log}")


if __name__ == "__main__":
    main()