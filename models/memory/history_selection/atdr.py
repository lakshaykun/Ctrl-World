"""03. Action-Transition Diversity Ranking."""

import torch
from torch import nn
import torch.nn.functional as F
from models.memory.history_selection.common import SelectorBase, mlp


class ATDR(SelectorBase):
    def __init__(self, z_dim, a_dim, p_dim, d=64, sigma=1.0):
        super().__init__(z_dim, a_dim, p_dim, d)
        self.transition = mlp(z_dim + a_dim + p_dim, d, d)
        self.d_proj, self.a_proj = nn.Linear(d, d), nn.Linear(d, d)
        self.physical_head = nn.Linear(d, p_dim)
        self.sigma = sigma

    def transitions(self, ctx, e):
        d = self.transition(
            torch.cat((ctx.z_next - ctx.z, ctx.a, ctx.p_next - ctx.p), -1)
        )
        r = (
            1 + F.cosine_similarity(self.d_proj(d), self.a_proj(e).unsqueeze(0), dim=-1)
        ) / 2
        return d, r

    def diversity(self, d, selected, ids):
        if not selected:
            return d.new_ones(len(ids))
        similarity = (
            1 + F.normalize(d[ids], dim=-1) @ F.normalize(d[selected], dim=-1).T
        ) / 2
        return (1 - similarity.max(-1).values).clamp(0, 1)

    def scores(self, ctx, m, e, q, selected, ids):
        d, r = self.transitions(ctx, e)
        return r[ids] * self.diversity(d, selected, ids)

    def dpp_loss(self, d, r, selected, eps=1e-5):
        if not selected:
            return d.sum() * 0
        h, rel = d[selected], r[selected]
        dist2 = (h[:, None] - h[None, :]).square().sum(-1)
        b = rel[:, None] * rel[None, :] * torch.exp(-dist2 / (2 * self.sigma**2))
        eye = torch.eye(len(selected), device=b.device, dtype=b.dtype)
        # FP32 is safe for linalg under mixed precision; gradients propagate.
        return -torch.linalg.slogdet((b + eps * eye).float()).logabsdet

    def auxiliary(self, ctx, oracle, m, e, q, selected, ids, scores, targets, chosen):
        d, r = self.transitions(ctx, e)
        # At each prefix compare same-size choices; normalize by cardinality.
        subset = [*selected, chosen]
        dpp = self.dpp_loss(d, r, subset) / len(subset)
        physical = F.mse_loss(self.physical_head(d), ctx.p_next - ctx.p)
        return 0.1 * dpp + physical
