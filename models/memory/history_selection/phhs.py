"""06. Prediction-Horizon-Aware History Selection."""

import math
import torch
from torch import nn
import torch.nn.functional as F
from models.memory.history_selection.common import (
    SelectorBase,
    context_pool,
)


class PHHS(SelectorBase):
    def __init__(self, z_dim, a_dim, p_dim, d=64):
        super().__init__(z_dim, a_dim, p_dim, d)
        self.h_query = nn.Linear(z_dim + 2 * d, d)
        self.q_proj = nn.Linear(d, d)
        self.m_proj = nn.Linear(d, d)
        self.weight = nn.Linear(d, 1)

    def horizon_scores(self, ctx, m, selected, ids):
        prefixes, _ = self.action_encoder(ctx.actions.unsqueeze(0))
        prefix = prefixes[0]
        h = prefix.shape[0]
        # Add selected-subset context so conditional targets can be fitted.
        c = context_pool(m, selected)
        qh = self.h_query(
            torch.cat((ctx.current.expand(h, -1), prefix, c.expand(h, -1)), -1)
        )
        r = self.m_proj(m[ids]) @ self.q_proj(qh).T / math.sqrt(self.d)
        w = self.weight(qh).squeeze(-1).softmax(0)
        return r, w

    def scores(self, ctx, m, e, q, selected, ids):
        r, w = self.horizon_scores(ctx, m, selected, ids)
        return r @ w

    def auxiliary(self, ctx, oracle, m, e, q, selected, ids, scores, targets, chosen):
        r, w = self.horizon_scores(ctx, m, selected, ids)
        delta = oracle.gains(
            selected, ids, objective=lambda s: oracle.loss(s, horizon=True)
        )
        # Equal-horizon scalar supervision prevents learned weights from
        # merely selecting easy near-term outcomes.
        return F.mse_loss(r, delta.detach())
