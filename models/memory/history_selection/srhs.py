"""01. Sequential Residual History Selection."""

import math
import torch
from torch import nn
import torch.nn.functional as F
from models.memory.history_selection.common import SelectorBase


class SRHS(SelectorBase):
    def __init__(self, z_dim, a_dim, p_dim, d=64):
        super().__init__(z_dim, a_dim, p_dim, d)
        self.q_proj = nn.Linear(d, d)
        self.m_proj = nn.Linear(d, d)
        self.gate = nn.Linear(2 * d, d)
        self.value = nn.Linear(d, d)

    def scores(self, ctx, m, e, q, selected, ids):
        return (self.m_proj(m[ids]) @ self.q_proj(q)) / math.sqrt(self.d)

    def update(self, q, m, chosen):
        for i in chosen:
            q = q - torch.sigmoid(self.gate(torch.cat((q, m[i])))) * self.value(m[i])
        return q

    def auxiliary(self, ctx, oracle, m, e, q, selected, ids, scores, targets, chosen):
        # Hard selected loss itself is detached. Expected negative gain is a
        # differentiable policy surrogate for the PDF's monotonicity penalty.
        return (torch.softmax(scores / 0.2, 0) * F.relu(-targets.detach())).sum()
