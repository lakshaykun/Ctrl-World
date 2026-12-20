"""Frozen Ctrl-World replay. No teacher or future image is handed to select()."""

import time
from pathlib import Path
import numpy as np
import torch
from models.memory.history_selection.replay import (
    Boundary,
    choose,
    context,
    pack,
    slots,
)


def worker():
    from configs.world_model import wm_args
    from inference.replay_baseline import agent

    args = wm_args(task_type="replay", dataset_names="droid")
    args.ckpt_path = "checkpoints/Ctrl-World/checkpoint-10000.pt"
    args.clip_model_path = "checkpoints/clip"
    args.svd_model_path = "checkpoints/svd"
    if (
        args.num_history,
        args.num_frames,
        args.pred_step,
        args.skip_step,
        args.num_inference_steps,
    ) != (6, 5, 5, 1, 50):
        raise ValueError("unsupported replay configuration")
    return agent(args)


def boundary(t, views, pose):
    return Boundary(t, torch.cat(list(views), dim=1).unsqueeze(0), pose)


def episode(model, split, identity, steps, seed):
    torch.manual_seed(seed)
    count = 4 * steps + 1
    poses, _, _, views, text, times = model.get_traj_info(
        identity, steps=count, split=split
    )
    if (
        len(views) != 3
        or any(
            v.shape != (count, 4, 24, 40) or not torch.isfinite(v).all() for v in views
        )
        or not np.array_equal(times, np.arange(count))
    ):
        raise ValueError("short, nonfinite or incompatible episode")
    return torch.as_tensor(poses, device=model.device, dtype=torch.float32), views, text


def predictor(model, records, plan, text):
    from retrieval.generate_teacher_pilot import infer_latents

    cache = {}

    def predict(current, actions, memory, *, seed, edges=None):
        if edges is not None:
            raise ValueError("Ctrl-World does not consume graph edges")
        ends = tuple(memory["end"].tolist())
        key = ends, seed
        if key not in cache:
            indices = slots([t // 4 - 1 for t in ends], len(records) - 1)
            history, cond = pack(records, indices, plan)
            generator = torch.Generator(device=model.device).manual_seed(seed)
            noise = torch.randn(
                (1, 5, 4, 72, 40),
                device=model.device,
                dtype=model.dtype,
                generator=generator,
            )
            with torch.random.fork_rng(devices=[torch.cuda.current_device()]):
                torch.manual_seed(seed)
                pred = infer_latents(
                    model, history, records[-1].latent, cond, text, noise, 50
                )
            if not torch.isfinite(pred).all():
                raise ValueError("invalid teacher")
            cache[key] = pred.transpose(0, 1).reshape(5, -1)
        return cache[key]

    return predict


@torch.no_grad()
def replay(model, method, selector, identity, steps, seed, out: Path):
    from eval.scripts.history_metrics import evaluate

    poses, views, text = episode(model, "val", identity, steps, seed)
    records = [boundary(0, [v[0] for v in views], poses[0])]
    diagnostics = []
    for step in range(steps):
        t = 4 * step
        plan = poses[t : t + 5]
        torch.cuda.synchronize()
        start = time.monotonic()
        ctx = context(records, plan)
        indices, detail = choose(
            method,
            ctx,
            seed * 1000 + step,
            selector,
            predictor(model, records, plan, text) if method == "ahsl" else None,
        )
        history, cond = pack(records, indices, plan)
        torch.cuda.synchronize()
        selected = time.monotonic()
        torch.manual_seed(seed * 1000 + step)
        # forward_wm only decodes references after denoising.
        _, gt, pred, z = model.forward_wm(
            cond,
            [v[t : t + 5] for v in views],
            records[-1].latent,
            his_cond=history,
            text=text,
            validate=True,
        )
        if not torch.isfinite(z).all():
            raise ValueError("invalid diffusion output")
        torch.cuda.synchronize()
        times = [records[i].time for i in indices]
        diagnostics.append(
            dict(
                step=step,
                indices=indices,
                times=times,
                ages=[t - x for x in times],
                unique=len(set(times)),
                sources=["initial" if i == 0 else "generated" for i in indices],
                padding=0 if method == "baseline" else 6 - len(detail["order"]),
                diffusion_seed=seed * 1000 + step,
                initial_slots=indices.count(0),
                pose_l2=[float(torch.dist(records[i].pose, plan[0])) for i in indices],
                selection_s=selected - start,
                inference_s=time.monotonic() - selected,
                **detail,
            )
        )
        np.savez_compressed(
            out / f"interaction_{step:03d}_start_{t}.npz",
            ground_truth=gt,
            prediction=pred,
            trajectory_id=identity,
            interaction_index=step,
            start_frame_index=t,
            instruction=text,
            fps=7,
            frame_indices=np.arange(t, t + 5),
        )
        records.append(boundary(t + 4, z[:, -1], plan[-1]))
    return dict(history=diagnostics, **evaluate(out, steps))
