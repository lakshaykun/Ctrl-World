"""Shared, single-trajectory PyTorch API. All candidate transitions precede t."""

from dataclasses import dataclass
from typing import Optional, Protocol
import math
import torch
from torch import Tensor, nn
import torch.nn.functional as F


@dataclass
class History:
    z: Tensor  # [N,Z] pre-transition state/visual embedding
    z_next: Tensor  # [N,Z] post-transition embedding
    a: Tensor  # [N,A] historical actions
    p: Tensor  # [N,P] physical state before transition
    p_next: Tensor  # [N,P] physical state after transition
    start: Tensor  # [N] strictly increasing transition start times
    end: Tensor  # [N] transition end times, <= current_time
    current: Tensor  # [Z] current visual/state embedding
    actions: Tensor  # [H,A] planned future actions, not future outcomes
    current_time: float

    def __post_init__(self):
        if self.z.ndim != 2:
            raise ValueError("expected [N,Z]")
        for value in vars(self).values():
            if isinstance(value, Tensor) and (
                value.device != self.z.device or not torch.isfinite(value).all()
            ):
                raise ValueError("history must be finite on one device")
        n = self.z.shape[0]
        if self.z.ndim != 2 or self.z_next.shape != self.z.shape:
            raise ValueError("z,z_next must have equal [N,Z] shape")
        if (
            self.a.ndim != 2
            or self.a.shape[0] != n
            or self.p.ndim != 2
            or self.p.shape[0] != n
            or self.p_next.shape != self.p.shape
        ):
            raise ValueError("invalid historical action or physical-state shape")
        if self.start.shape != (n,) or self.end.shape != (n,):
            raise ValueError("timestamps must be [N]")
        if self.current.shape != self.z.shape[1:]:
            raise ValueError("current must be [Z]")
        if (
            self.actions.ndim != 2
            or self.actions.shape[0] < 1
            or self.actions.shape[1] != self.a.shape[1]
        ):
            raise ValueError("actions must be non-empty [H,A]")
        if (
            not torch.isfinite(self.start).all()
            or not torch.isfinite(self.end).all()
            or not math.isfinite(self.current_time)
        ):
            raise ValueError("timestamps must be finite")
        if not (
            (self.start < self.end).all() and (self.end <= self.current_time).all()
        ):
            raise ValueError("all transitions must be completed observations")
        if n > 1 and not (self.start[1:] > self.start[:-1]).all():
            raise ValueError("history must be sorted by strictly increasing start time")

    @property
    def n(self):
        return self.z.shape[0]

    def remaining(self, selected):
        return [i for i in range(self.n) if i not in selected]

    def raw(self):
        return torch.cat(
            (self.z, self.a, self.p, self.z_next - self.z, self.p_next - self.p), -1
        )


class Predictor(Protocol):
    def __call__(
        self,
        current: Tensor,
        actions: Tensor,
        memory: dict,
        *,
        seed: int,
        edges: Optional[Tensor] = None,
    ) -> Tensor:
        """Return [H,F] future representations. Only selected rows are provided.

        edges, if supplied, is a boolean [|S|,|S|] adjacency (source, target).
        A real IDAR teacher must actually use this adjacency to predict.
        The seed must control all rollout noise for matched comparisons.
        """
        ...


def selected_memory(ctx, indices, validity=None):
    """Chronological order; validity aligned to original indices, not history."""
    indices = list(indices)
    if len(set(indices)) != len(indices) or any(not 0 <= i < ctx.n for i in indices):
        raise ValueError("duplicate or invalid transition")
    order = sorted(range(len(indices)), key=indices.__getitem__)
    ids = [indices[i] for i in order]
    result = {
        key: getattr(ctx, key)[ids]
        for key in ("z", "z_next", "a", "p", "p_next", "start", "end")
    }
    if validity is not None:
        result["state_validity"] = validity[order]
    return result


class Oracle:
    """Training only: detached teacher utility, cached per example.

    y is [H,F] in the same representation as predictor output.
    Optionally provide a frozen encoder and a custom loss_per_horizon.
    All teacher comparisons reuse exactly the same seed set.
    """

    def __init__(
        self,
        predictor,
        ctx,
        y,
        *,
        seeds=(0,),
        encoder=None,
        loss_per_horizon=None,
        alternative=None,
    ):
        if not seeds:
            raise ValueError("need >=1 matched seed")
        self.predictor, self.ctx = predictor, ctx
        if isinstance(predictor, nn.Module):
            predictor.eval()
        self.encoder = encoder if encoder is not None else nn.Identity()
        if isinstance(self.encoder, nn.Module):
            self.encoder.eval()
        self.loss_fn = loss_per_horizon or self._mse
        self.seeds = tuple(seeds)
        with torch.no_grad():
            self.y = self.encoder(y).detach()
            self.alt = None
            if alternative is not None:
                a2, y2 = alternative
                if a2.shape != ctx.actions.shape or y2.shape != y.shape:
                    raise ValueError(
                        "paired actions and futures must have matching shape"
                    )
                self.alt = (a2, self.encoder(y2).detach())
        self.cache = {}

    @staticmethod
    def _mse(pred, target):
        return (pred - target).square().reshape(pred.shape[0], -1).mean(-1)

    @torch.no_grad()
    def rollouts(self, selected, *, alternative=False, graph=False, removed=None):
        ids = tuple(sorted(selected))
        key = (ids, alternative, graph, removed)
        if key not in self.cache:
            a = self.alt[0] if alternative else self.ctx.actions
            adj = None
            if graph:
                tt = self.ctx.start[list(ids)]
                adj = tt[:, None] < tt[None, :]
                if removed is not None:
                    i, j = removed
                    adj[ids.index(i), ids.index(j)] = False
            memory = selected_memory(self.ctx, ids)
            self.cache[key] = torch.stack(
                [
                    self.encoder(
                        self.predictor(self.ctx.current, a, memory, seed=s, edges=adj)
                    ).detach()
                    for s in self.seeds
                ]
            )
        return self.cache[key]

    @torch.no_grad()
    def loss(self, selected, *, horizon=False, graph=False, removed=None):
        pred = self.rollouts(selected, graph=graph, removed=removed)
        errors = torch.stack([self.loss_fn(p, self.y) for p in pred]).mean(0)
        if errors.shape != (self.ctx.actions.shape[0],):
            raise ValueError("loss_per_horizon must return [H]")
        return errors if horizon else errors.mean()

    @torch.no_grad()
    def cadm_loss(self, selected):
        if self.alt is None:
            raise ValueError(
                "CADM requires matched-state paired counterfactual/reference outcomes"
            )
        delta_ref = self.y - self.alt[1]
        delta = self.rollouts(selected) - self.rollouts(selected, alternative=True)
        return (delta - delta_ref).square().mean()

    def gains(self, selected, candidates, *, objective=None):
        objective = objective or self.loss
        base = objective(selected)
        return torch.stack([base - objective([*selected, i]) for i in candidates])

    def synergy(self, selected, pairs, *, objective=None):
        objective = objective or self.loss
        base = objective(selected)
        return torch.stack(
            [
                objective([*selected, i])
                + objective([*selected, j])
                - objective([*selected, i, j])
                - base
                for i, j in pairs
            ]
        )


@dataclass
class Selection:
    indices: list  # chronological, original history row IDs
    retrieval_order: list  # order in which selections were made
    state_validity: Optional[Tensor] = None  # SIMR weights, chronological


def mlp(in_dim, d, out_dim=1):
    return nn.Sequential(nn.Linear(in_dim, d), nn.GELU(), nn.Linear(d, out_dim))


def rank_terms(scores, targets, tau=0.2, eps=1e-6):
    """Numerator and denominator for weighted sequential ranking (PDF Sec. 4)."""
    targets = targets.detach()
    gap = targets[:, None] - targets[None, :]
    weights = torch.where(gap > eps, gap, torch.zeros_like(gap))
    loss = F.softplus((scores[None, :] - scores[:, None]) / tau)
    return (weights * loss).sum(), weights.sum()


def rank_loss(scores, targets, tau=0.2, eps=1e-6):
    num, den = rank_terms(scores, targets, tau, eps)
    return num / (den + eps)


def list_loss(scores, targets, tau_s=0.2, tau_t=0.2):
    p = F.softmax(targets.detach() / tau_t, dim=0)
    return F.kl_div(F.log_softmax(scores / tau_s, dim=0), p, reduction="sum")


def normalize(x):
    # Standardization per candidate pool; avoid unstable division for N=1.
    return (x - x.mean()) / (x.std(unbiased=False) + 1e-5)


def context_pool(m, selected):
    return m[selected].mean(0) if selected else m.new_zeros(m.shape[-1])


def uncertainty(predictor, ctx, selected, seeds=(0, 1, 2, 3), encoder=None):
    """Trace of per-horizon latent rollout covariance, averaged over time."""
    if len(seeds) < 2:
        raise ValueError("uncertainty requires >=2 stochastic rollouts")
    with torch.no_grad():
        pred = [
            predictor(
                ctx.current,
                ctx.actions,
                selected_memory(ctx, selected),
                seed=s,
                edges=None,
            )
            for s in seeds
        ]
        if encoder is not None:
            pred = [encoder(x) for x in pred]
        roll = torch.stack(pred).reshape(len(seeds), ctx.actions.shape[0], -1)
        return roll.var(0, unbiased=True).sum(-1).mean()


class SelectorBase(nn.Module):
    def __init__(self, z_dim, a_dim, p_dim, d=64):
        super().__init__()
        self.d = d
        self.memory_encoder = mlp(2 * z_dim + a_dim + 2 * p_dim, d, d)
        self.action_encoder = nn.GRU(a_dim, d, batch_first=True)
        self.query = nn.Linear(z_dim + d, d)
        self.utility_head = mlp(4 * d, d)

    def encode(self, ctx):
        prefix, _ = self.action_encoder(ctx.actions.unsqueeze(0))
        e = prefix[0, -1]
        m = self.memory_encoder(ctx.raw())
        q = self.query(torch.cat((ctx.current, e)))
        return m, e, q

    def context(self, m, e, q, selected, ids):
        c = context_pool(m, selected)
        return torch.cat((m[ids], torch.cat((q, c, e)).expand(len(ids), -1)), -1)

    def utility(self, m, e, q, selected, ids):
        return self.utility_head(self.context(m, e, q, selected, ids)).squeeze(-1)

    def scores(self, ctx, m, e, q, selected, ids):
        return self.utility(m, e, q, selected, ids)

    def update(self, q, m, chosen):
        return q

    def auxiliary(self, ctx, oracle, m, e, q, selected, ids, scores, targets, chosen):
        return scores.sum() * 0

    def objective(self, oracle, selected):
        return oracle.loss(selected)

    def train_step(self, ctx, oracle, budget, *, teacher_forcing=False):
        """Ranking + listwise + method-specific loss on sequential prefixes."""
        m, e, q = self.encode(ctx)
        selected = []
        rank_num = m.sum() * 0
        rank_den = m.new_zeros(())
        extras = []
        while len(selected) < min(max(0, budget), ctx.n):
            ids = ctx.remaining(selected)
            scores = self.scores(ctx, m, e, q, selected, ids)
            target = oracle.gains(
                selected, ids, objective=lambda s: self.objective(oracle, s)
            )
            num, den = rank_terms(scores, target)
            rank_num, rank_den = rank_num + num, rank_den + den
            chosen = ids[int((target if teacher_forcing else scores.detach()).argmax())]
            extras.append(
                list_loss(scores, target)
                + F.mse_loss(scores, target.detach())
                + self.auxiliary(
                    ctx, oracle, m, e, q, selected, ids, scores, target, chosen
                )
            )
            selected.append(chosen)
            q = self.update(q, m, [chosen])
        return rank_num / (rank_den + 1e-6) + (
            torch.stack(extras).mean() if extras else m.sum() * 0
        )

    @torch.no_grad()
    def select(self, ctx, budget, **kwargs):
        m, e, q = self.encode(ctx)
        selected = []
        while len(selected) < min(max(0, budget), ctx.n):
            ids = ctx.remaining(selected)
            scores = self.scores(ctx, m, e, q, selected, ids)
            if kwargs.get("trace") is not None:
                kwargs["trace"].append(dict(ids=ids, scores=scores.tolist()))
            chosen = ids[int(scores.argmax())]
            selected.append(chosen)
            q = self.update(q, m, [chosen])
        return Selection(sorted(selected), selected)
