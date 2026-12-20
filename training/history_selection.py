"""Small selector-only feasibility fit on observed training transitions."""

import torch
from inference.history_replay import boundary, episode, predictor
from models.memory.history_selection import METHODS, Oracle
from models.memory.history_selection.replay import context


def fit(model, method, config, progress):
    torch.manual_seed(config["seed"])
    net = METHODS[method](48, 7, 7).to(model.device)
    optimizer = torch.optim.Adam(net.parameters(), lr=config["lr"])
    n = config["boundaries"]
    losses = []
    for i, identity in enumerate(config["ids"]):
        seed = config["seed"] + i
        poses, views, text = episode(model, "train", identity, n + 1, seed)
        records = [
            boundary(t, [v[t] for v in views], poses[t]) for t in range(0, 4 * n + 1, 4)
        ]
        plan = poses[4 * n :]
        ctx = context(records, plan)
        target = torch.stack([v[4 * n :] for v in views], 1).float().flatten(1)
        oracle = Oracle(
            predictor(model, records, plan, text), ctx, target, seeds=(seed,)
        )
        for _ in range(config["epochs"]):
            optimizer.zero_grad(set_to_none=True)
            loss = net.train_step(ctx, oracle, 6, teacher_forcing=True)
            if not torch.isfinite(loss):
                raise ValueError("nonfinite selector loss")
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 1, error_if_nonfinite=True)
            optimizer.step()
            losses.append(loss.item())
        progress(i + 1)
        del oracle
    return net.eval(), losses
