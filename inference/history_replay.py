"""Frozen Ctrl-World replay. No teacher or future image is handed to select()."""

import hashlib
import io
import time
from pathlib import Path
import numpy as np
import torch
from models.memory.history_selection.replay import (
    Boundary,
    choose,
    choose_matched,
    clip_frame,
    choose_clip,
    context,
    pack,
    slots,
    update_bank,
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


def episode(model, split, identity, steps, seed, *, start=0):
    torch.manual_seed(seed)
    count = 4 * steps + 1
    poses, _, _, views, text, times = model.get_traj_info(
        identity, start_idx=start, steps=count, split=split
    )
    if (
        len(views) != 3
        or any(
            v.shape != (count, 4, 24, 40) or not torch.isfinite(v).all() for v in views
        )
        or not np.array_equal(times, np.arange(start, start + count))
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


def tensor_digest(*values: torch.Tensor) -> str:
    """Fingerprint exact tensor inputs, including BF16, without changing precision."""
    h = hashlib.sha256()
    for x in values:
        h.update(str((x.dtype, tuple(x.shape))).encode())
        h.update(x.detach().contiguous().view(torch.uint8).cpu().numpy().tobytes())
    return h.hexdigest()


@torch.no_grad()
def replay(model, method, selector, identity, steps, seed, out: Path, *,
           prefix_cache=None, matched=None, clip_k=None, verify_clip=False):
    from eval.scripts.history_metrics import evaluate

    poses, views, text = episode(model, "val", identity, steps, seed)
    records = [boundary(0, [v[0] for v in views], poses[0])]
    dense = records.copy()
    embeddings = []
    bounded = method in {"fifo", "visual"}
    bank = []
    diagnostics = []
    for step in range(steps):
        t = 4 * step
        plan = poses[t : t + 5]
        torch.cuda.synchronize()
        start = time.monotonic()
        active = clip_k is not None and t >= 12
        if active:
            for frame in dense[len(embeddings):]:
                embeddings.append(clip_frame(model.model.pipeline, frame.latent))
            indices, detail = choose_clip(
                embeddings, clip_k, recent=method == "recent", policy=method,
                seed=seed * 1000 + step,
            )
        elif bounded:
            records = [records[0], *bank, records[-1]]
            indices = [0] * (6 - len(bank)) + list(range(1, len(bank) + 1))
            detail = dict(order=[r.time // 4 for r in bank])
            if not torch.equal(records[-1].pose, plan[0]):
                raise ValueError("current pose mismatch")
        elif matched is not None:
            indices, detail = choose_matched(
                method, context(records, plan), seed * 1000 + step, selector, **matched
            )
        else:
            indices, detail = choose(
                "baseline" if clip_k is not None else method,
                context(records, plan),
                seed * 1000 + step,
                selector,
                predictor(model, records, plan, text) if method == "ahsl" else None,
            )
        pool = dense if active else records
        history, cond = pack(pool, indices, plan, slots_count=clip_k if active else 6)
        torch.cuda.synchronize()
        selected = time.monotonic()
        torch.manual_seed(seed * 1000 + step)
        reference = [v[t : t + 5] for v in views]
        current = records[-1].latent
        # Only the six-slot warm-up is shared, within this single frozen worker.
        key = None
        hit = False
        dense_cache = clip_k is not None and step < 3
        legacy_cache = clip_k is None and method in {"recent", "random", "spaced", "phhs"} and step <= 6
        if prefix_cache is not None and (dense_cache or legacy_cache):
            key = (identity, seed, step, text, tuple(indices),
                   tensor_digest(torch.as_tensor(cond), current, history, *reference))
            hit = key in prefix_cache
        if hit:
            if dense_cache:
                archive, block, ref_hash = prefix_cache[key]
                z = block.to(current.device)
                endpoint = z[:, -1]
            else:
                archive, endpoint = prefix_cache[key]
                endpoint = endpoint.to(current.device)
        else:
            # References are only decoded after denoising.
            _, gt, pred, z = model.forward_wm(
                cond, reference, current, his_cond=history, text=text, validate=True,
                history_length=clip_k if active else None,
            )
            if not torch.isfinite(z).all():
                raise ValueError("invalid diffusion output")
            endpoint = z[:, -1]
        torch.cuda.synchronize()
        if verify_clip:
            detail["reference_hash"] = ref_hash if hit and dense_cache else tensor_digest(torch.as_tensor(gt))
            if step < 3:
                detail["warmup_hash"] = tensor_digest(current, z)
        times = [pool[i].time for i in indices]
        if bounded:
            if step < 8:
                detail["prefix"] = tensor_digest(
                    torch.as_tensor(cond), current, history, *reference,
                    torch.as_tensor(pred), endpoint,
                )
            # Logical tensor payload, excluding temporaries and allocator overhead.
            detail["retained_bytes"] = [
                sum(x.numel() * x.element_size() for x in (r.latent, r.pose))
                for r in records
            ]
            if t:
                begin = time.monotonic()
                detail["write"] = update_bank(bank, records[-1], method)
                torch.cuda.synchronize()
                detail["update_s"] = time.monotonic() - begin
        diagnostics.append(
            dict(
                step=step,
                # Keep local slots for pose lookup and log absolute endpoint IDs.
                indices=[x // 4 for x in times] if bounded else indices,
                times=times,
                ages=[t - x for x in times],
                unique=len(set(times)),
                sources=["initial" if i == 0 else "generated" for i in indices],
                padding=0 if method == "baseline" or (clip_k is not None and not active) else detail.get("warmup_slots", 6 - len(detail["order"])),
                diffusion_seed=seed * 1000 + step,
                initial_slots=indices.count(0),
                pose_l2=[float(torch.dist(pool[i].pose, plan[0])) for i in indices],
                selection_s=selected - start,
                inference_s=time.monotonic() - selected,
                **({"prefix_cache_hit": hit} if prefix_cache is not None else {}),
                **detail,
            )
        )
        path = out / f"interaction_{step:03d}_start_{t}.npz"
        if hit:
            path.write_bytes(archive)
        else:
            store = key is not None and (dense_cache or method == "recent") and len(prefix_cache) < 700
            target = io.BytesIO() if store else path
            np.savez_compressed(
                target, ground_truth=gt, prediction=pred, trajectory_id=identity,
                interaction_index=step, start_frame_index=t, instruction=text,
                fps=7, frame_indices=np.arange(t, t + 5),
            )
            if store:
                archive = target.getvalue()
                path.write_bytes(archive)
                if dense_cache:
                    prefix_cache[key] = archive, z.detach().to("cpu", copy=True), tensor_digest(torch.as_tensor(gt))
                else:
                    prefix_cache[key] = archive, endpoint.detach().to("cpu", copy=True)
        if bounded:
            records = [records[0], boundary(t + 4, endpoint, plan[-1])]
        else:
            records.append(boundary(t + 4, endpoint, plan[-1]))
            if clip_k is not None:
                dense.extend(boundary(t + j, z[:, j], plan[j]) for j in range(1, 5))
    metrics = evaluate(out, steps, banks=diagnostics) if bounded else evaluate(out, steps)
    return dict(history=diagnostics, **metrics)


@torch.no_grad()
def audit_eviction(model, identity: str, seed: int) -> dict:
    """Compare writes on identical encoded training views before generation."""
    from eval.scripts.history_metrics import bank_diversity

    torch.manual_seed(seed)
    poses, _, rgb, views, _, times = model.get_traj_info(
        identity, start_idx=0, steps=37, split="train"
    )
    if not np.array_equal(times, np.arange(37)):
        raise ValueError("expected consecutive training frames")
    result = {}
    for method in ("fifo", "temporal", "visual"):
        bank = []
        writes = []
        for t in range(4, 37, 4):
            entry = boundary(t, [v[t] for v in views], torch.as_tensor(poses[t]))
            write = update_bank(bank, entry, method)
            if "evicted" in write:
                write["lpips_diversity"] = bank_diversity(np.asarray(rgb), write["retained"])
            writes.append(write)
        result[method] = writes
    for fifo, temporal in zip(result["fifo"], result["temporal"]):
        if fifo["retained"] != temporal["retained"]:
            raise ValueError("uniform gaps should reproduce FIFO")
    return result
