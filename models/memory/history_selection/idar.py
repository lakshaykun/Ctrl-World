"""02. Interaction-Dependency-Aware Ranking."""

import torch
from torch import nn
import torch.nn.functional as F
from models.memory.history_selection.common import SelectorBase, mlp, context_pool


class IDAR(SelectorBase):
    def __init__(self, z_dim, a_dim, p_dim, d=64, edge_samples=8, edge_tau=0.1):
        super().__init__(z_dim, a_dim, p_dim, d)
        self.event = mlp(2 * z_dim + a_dim, d, d)
        self.edge = mlp(3 * d + 1, d)
        self.value = nn.Linear(d, d)
        self.score = mlp(4 * d, d)
        self.edge_samples, self.edge_tau = edge_samples, edge_tau

    def graph(self, ctx, e):
        v = self.event(torch.cat((ctx.z, ctx.a, ctx.z_next), -1))
        n = ctx.n
        if not n:
            return (
                v,
                v.new_empty((0, 0)),
                torch.empty((0, 0), dtype=torch.bool, device=v.device),
            )
        dt = ctx.start[None, :] - ctx.start[:, None]
        allowed = dt > 0
        # b[i,j], softmax over incoming edges i for each destination j.
        edges = torch.cat(
            (
                v[:, None].expand(-1, n, -1),
                v[None].expand(n, -1, -1),
                e.expand(n, n, -1),
                dt.to(v.dtype).unsqueeze(-1),
            ),
            -1,
        )
        b = self.edge(edges).squeeze(-1)
        exp = torch.softmax(b.masked_fill(~allowed, -1e9), dim=0) * allowed
        alpha = exp / exp.sum(0, keepdim=True).clamp_min(1e-8)
        return v + alpha.T @ self.value(v), b, allowed

    def scores(self, ctx, m, e, q, selected, ids):
        v, _, _ = self.graph(ctx, e)
        c = context_pool(v, selected)
        return self.score(
            torch.cat((v[ids], torch.cat((e, q, c)).expand(len(ids), -1)), -1)
        ).squeeze(-1)

    def auxiliary(self, ctx, oracle, m, e, q, selected, ids, scores, targets, chosen):
        # Ablate only edges whose endpoints are both in the selected subset.
        # At the initial step no valid two-node subset exists; skip.
        subset = sorted([*selected, chosen])
        if len(subset) < 2:
            return scores.sum() * 0
        _, b, allowed = self.graph(ctx, e)
        pairs = [(i, j) for i in subset for j in subset if bool(allowed[i, j])]
        perm = torch.randperm(len(pairs))[: self.edge_samples].tolist()
        pairs = [pairs[k] for k in perm]
        if not pairs:
            return scores.sum() * 0
        full = oracle.loss(subset, graph=True)
        target = torch.stack(
            [oracle.loss(subset, graph=True, removed=(i, j)) - full for i, j in pairs]
        )
        logits = torch.stack([b[i, j] for i, j in pairs])
        return F.mse_loss(logits.sigmoid(), (target.detach() / self.edge_tau).sigmoid())
