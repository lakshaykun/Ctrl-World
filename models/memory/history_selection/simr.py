"""08. State-Invalidation-Aware Memory Ranking."""

import torch
from torch import nn
import torch.nn.functional as F
from models.memory.history_selection.common import SelectorBase, Selection, mlp


class SIMR(SelectorBase):
    def __init__(self, z_dim, a_dim, p_dim, d=64):
        super().__init__(z_dim, a_dim, p_dim, d)
        self.state = mlp(z_dim + p_dim, d, d)
        self.event = mlp(z_dim + a_dim + p_dim, d, d)
        self.hazard = mlp(4 * d + a_dim, d)
        self.combine = nn.Linear(2 * d, d)

    def validity(self, ctx):
        state = self.state(torch.cat((ctx.z_next, ctx.p_next), -1))
        event = self.event(
            torch.cat((ctx.z_next - ctx.z, ctx.a, ctx.p_next - ctx.p), -1)
        )
        n = ctx.n
        if not n:
            empty = state.new_empty(0)
            return (
                state,
                event,
                empty,
                empty.reshape(0, 0),
                torch.empty((0, 0), device=state.device, dtype=torch.bool),
            )
        mem = torch.cat((state, event), -1)
        features = torch.cat(
            (
                mem[:, None].expand(-1, n, -1),
                mem[None].expand(n, -1, -1),
                ctx.a[None].expand(n, -1, -1),
            ),
            -1,
        )
        logits = self.hazard(features).squeeze(-1)
        later = (ctx.end[:, None] <= ctx.start[None, :]) & (
            ctx.start[:, None] < ctx.start[None, :]
        )
        # Stable product of survival probabilities in log space.
        log_survival = torch.where(
            later, F.logsigmoid(-logits), torch.zeros_like(logits)
        ).sum(-1)
        return state, event, log_survival.exp(), logits, later

    def encode(self, ctx):
        _, e, q = super().encode(ctx)
        state, event, v, _, _ = self.validity(ctx)
        # Gating only the state representation; historical event unchanged.
        m = self.combine(torch.cat((state * v[:, None], event), -1))
        return m, e, q

    def hazard_loss(self, ctx, invalidation, at_risk=None):
        """invalidation[i,j]=1 if event j invalidates fact i at risk.
        at_risk marks known, still-valid facts before event j; unknown labels
        may be encoded as NaN. No supervision from future observations.
        """
        _, _, _, logits, later = self.validity(ctx)
        if invalidation.shape != logits.shape:
            raise ValueError("invalidation labels must be [N,N]")
        mask = later & torch.isfinite(invalidation)
        if at_risk is not None:
            if at_risk.shape != logits.shape:
                raise ValueError("at_risk must be [N,N]")
            mask = mask & at_risk.bool()
        if not mask.any():
            return logits.sum() * 0
        return F.binary_cross_entropy_with_logits(
            logits[mask], invalidation[mask].to(logits)
        )

    def train_step(
        self, ctx, oracle, budget, *, invalidation, at_risk=None, teacher_forcing=False
    ):
        return super().train_step(
            ctx, oracle, budget, teacher_forcing=teacher_forcing
        ) + self.hazard_loss(ctx, invalidation, at_risk)

    @torch.no_grad()
    def select(self, ctx, budget, **kwargs):
        result = super().select(ctx, budget)
        _, _, v, _, _ = self.validity(ctx)
        return Selection(result.indices, result.retrieval_order, v[result.indices])
