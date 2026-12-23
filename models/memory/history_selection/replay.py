"""One history record per four-frame interaction boundary, never per camera."""

import random
import json
from dataclasses import dataclass
import torch
from torch import Tensor
from models.memory.history_selection.common import History

BUDGET = 6


@dataclass(frozen=True)
class Boundary:
    time: int
    latent: Tensor
    pose: Tensor


def context(records: list[Boundary], plan: Tensor) -> History:
    if not records or plan.shape != (5, 7):
        raise ValueError("need current observation and five poses")
    for i, r in enumerate(records):
        if r.time != 4 * i or r.latent.shape != (1, 4, 72, 40) or r.pose.shape != (7,):
            raise ValueError("invalid time, packed views or pose")
    p = torch.stack([r.pose for r in records]).float()
    if not torch.equal(p[-1], plan[0].float()):
        raise ValueError("plan does not start at current pose")
    images = torch.cat([r.latent for r in records]).float()
    if not torch.isfinite(images).all():
        raise ValueError("nonfinite latent")
    # Preserve camera identity and coarse spatial layout.
    z = torch.nn.functional.adaptive_avg_pool2d(images, (6, 2)).flatten(1)
    t = torch.arange(len(records), device=p.device) * 4
    return History(
        z[:-1],
        z[1:],
        p[1:],
        p[:-1],
        p[1:],
        t[:-1],
        t[1:],
        z[-1],
        plan.float(),
        records[-1].time,
    )


def slots(rows: list[int], n: int) -> list[int]:
    if (
        len(rows) > BUDGET
        or sorted(set(rows)) != rows
        or any(not 0 <= i < n for i in rows)
    ):
        raise ValueError("invalid selected transitions")
    return [0] * (BUDGET - len(rows)) + [i + 1 for i in rows]


def choose(method: str, ctx: History, seed: int, selector=None, predictor=None):
    n = ctx.n
    if method == "baseline":
        return [0, 0] + [max(0, n + 1 - offset) for offset in (8, 6, 4, 2)], {}
    if method == "recent":
        order = list(range(max(0, n - BUDGET), n))
    elif method == "spaced":
        # Span the available transitions, including the current endpoint.
        order = list(range(n)) if n <= BUDGET else [
            round(k * (n - 1) / (BUDGET - 1)) for k in range(BUDGET)
        ]
    elif method == "random":
        order = random.Random(seed).sample(range(n), min(n, BUDGET))
    else:
        from models.memory.history_selection import METHODS

        if (
            method not in METHODS
            or type(selector) is not METHODS[method]
            or selector.training
        ):
            raise ValueError("require matching fitted selector in eval mode")
        trace = []

        def check(_, inputs, out):
            if not torch.isfinite(out).all():
                raise ValueError("nonfinite selector output")

        hooks = [
            m.register_forward_hook(check)
            for m in selector.modules()
            if isinstance(m, torch.nn.Linear)
        ]
        try:
            selected = selector.select(ctx, BUDGET, predictor=predictor, trace=trace)
        finally:
            for hook in hooks:
                hook.remove()
        json.dumps(trace, allow_nan=False)
        if sorted(selected.retrieval_order) != selected.indices:
            raise ValueError("inconsistent retrieval order")
        return slots(selected.indices, n), dict(
            order=selected.retrieval_order,
            trace=trace,
            validity=None
            if selected.state_validity is None
            else selected.state_validity.tolist(),
        )
    return slots(sorted(order), n), dict(order=order)


def pack(records: list[Boundary], indices: list[int], plan: Tensor):
    if (
        len(indices) != 6
        or indices != sorted(indices)
        or indices[0] < 0
        or indices[-1] >= len(records)
    ):
        raise ValueError("invalid replay slots")
    selected = [records[i] for i in indices]
    return (
        torch.cat([r.latent for r in selected]).unsqueeze(0),
        torch.cat([torch.stack([r.pose for r in selected]), plan]).cpu().numpy(),
    )
