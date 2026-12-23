"""Selector-only training with optional PHHS horizon-loss caching."""

import hashlib
import json
import random

import torch
from inference.history_replay import boundary, episode, predictor, tensor_digest
from models.memory.history_selection import METHODS, Oracle
from models.memory.history_selection.replay import context


def window_order(config: dict):
    """Yield (window index, episode, start, update) in optimizer order."""
    offsets = config.get("offsets", [0])
    windows = [(i, t) for i in config["ids"] for t in offsets]
    if "offsets" not in config:
        for index, (identity, start) in enumerate(windows):
            for epoch in range(config["epochs"]):
                yield index, identity, start, epoch
        return
    rng = random.Random(config["seed"])
    indices = list(range(len(windows)))
    for epoch in range(config["epochs"]):
        rng.shuffle(indices)
        for index in indices:
            yield index, *windows[index], epoch


class HorizonTeacher(Oracle):
    """PHHS only uses losses from greedy teacher-forced subsets."""

    def __init__(self, predictor, ctx, target, *, seeds):
        super().__init__(predictor, ctx, target, seeds=seeds)
        self.errors = {}

    def loss(self, selected, *, horizon=False):
        key = ",".join(map(str, sorted(selected)))
        if key not in self.errors:
            if self.predictor is None:
                raise ValueError("incomplete cached teacher path")
            self.errors[key] = super().loss(selected, horizon=True)
        row = self.errors[key]
        return row if horizon else row.mean()

    def freeze(self):
        # Drop full diffusion rollouts, the predictor closure and its latent cache.
        self.cache.clear()
        self.predictor = None
        self.y = None

    def restore(self, data, metadata):
        if data["metadata"] != metadata:
            raise ValueError("teacher window identity changed")
        for key, values in data["errors"].items():
            row = torch.tensor(values, dtype=torch.float32, device=self.ctx.z.device)
            if row.shape != (5,) or not torch.isfinite(row).all() or (row < 0).any():
                raise ValueError("invalid cached teacher losses")
            self.errors[key] = row
        self.freeze()


def training_window(model, identity, start, n, seed, *, compact=False):
    poses, views, text = episode(model, "train", identity, n + 1, seed, start=start)
    records = [
        boundary(t, [v[t] for v in views], poses[t]) for t in range(0, 4 * n + 1, 4)
    ]
    plan = poses[4 * n :]
    ctx = context(records, plan)
    target = torch.stack([v[4 * n :] for v in views], 1).float().flatten(1)
    teacher = HorizonTeacher if compact else Oracle
    oracle = teacher(
        predictor(model, records, plan, text), ctx, target, seeds=(seed,)
    )
    return ctx, oracle


def fit(model, method, config, progress, *, cache_dir=None, cache_hashes=None):
    if cache_dir is not None and (method != "phhs" or cache_hashes is None):
        raise ValueError("horizon cache supports only PHHS")
    torch.manual_seed(config["seed"])
    net = METHODS[method](48, 7, 7).to(model.device)
    optimizer = torch.optim.Adam(net.parameters(), lr=config["lr"])
    losses = []
    # Cache teacher predictions across epochs only until the last use of a window.
    windows = {}
    for index, identity, start, epoch in window_order(config):
        if index not in windows:
            windows[index] = training_window(
                model, identity, start, config["boundaries"], config["seed"] + index,
                compact=cache_dir is not None,
            )
        ctx, oracle = windows[index]
        if cache_dir is not None and epoch == 0:
            path = cache_dir / f"{index}.json"
            metadata = dict(
                version=1, identity=identity, start=start, seed=config["seed"] + index,
                boundaries=config["boundaries"], budget=6,
                features=tensor_digest(ctx.raw(), ctx.current, ctx.actions, oracle.y),
            )
            if path.name in cache_hashes:
                if path.is_symlink() or path.stat().st_size > 65536:
                    raise ValueError("invalid teacher file")
                raw = path.read_bytes()
                if hashlib.sha256(raw).hexdigest() != cache_hashes[path.name]:
                    raise ValueError("teacher cache hash mismatch")
                oracle.restore(json.loads(raw), metadata)
        optimizer.zero_grad(set_to_none=True)
        loss = net.train_step(ctx, oracle, 6, teacher_forcing=True)
        if not torch.isfinite(loss):
            raise ValueError("nonfinite selector loss")
        if cache_dir is not None and epoch == 0:
            if oracle.predictor is not None:
                oracle.freeze()
                payload = dict(metadata=metadata, errors={
                    key: tensor.tolist() for key, tensor in oracle.errors.items()
                })
                raw = json.dumps(payload, allow_nan=False).encode()
                with path.open("xb") as stream:
                    stream.write(raw)
                cache_hashes[path.name] = hashlib.sha256(raw).hexdigest()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), 1, error_if_nonfinite=True)
        optimizer.step()
        losses.append(loss.item())
        if "offsets" in config:
            progress(len(losses))
        if epoch + 1 == config["epochs"]:
            del windows[index]
            if "offsets" not in config:
                progress(index + 1)
    return net.eval(), losses
