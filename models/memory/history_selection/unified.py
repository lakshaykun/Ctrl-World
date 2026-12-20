"""Section 4: SRHS + ATDR + CMSL, optional IDAR scorer."""

import torch
from torch import nn
import torch.nn.functional as F
from models.memory.history_selection.cmsl import CMSL
from models.memory.history_selection.atdr import ATDR
from models.memory.history_selection.idar import IDAR
from models.memory.history_selection.common import normalize, context_pool


class UnifiedSelector(CMSL):
    def __init__(self, z_dim, a_dim, p_dim, d=64, shortlist=8, use_dependency=False):
        super().__init__(z_dim, a_dim, p_dim, d, shortlist)
        self.gate = nn.Linear(2 * d, d)
        self.value = nn.Linear(d, d)
        self.atdr = ATDR(z_dim, a_dim, p_dim, d)
        self.idar = IDAR(z_dim, a_dim, p_dim, d) if use_dependency else None
        self.weights = nn.Linear(3 * d, 4)

    def update(self, q, m, chosen):
        for i in chosen:
            q = q - torch.sigmoid(self.gate(torch.cat((q, m[i])))) * self.value(m[i])
        return q

    def considered(self, ctx, m, e, q, selected, ids, slots):
        u = self.utility(m, e, q, selected, ids)
        d, r = self.atdr.transitions(ctx, e)
        rd = r[ids] * self.atdr.diversity(d, selected, ids)
        dep = (
            self.idar.scores(ctx, m, e, q, selected, ids)
            if self.idar is not None
            else u * 0
        )
        pairs = self.candidate_pairs(ids, u + rd, slots)
        psi = (
            self.pair_prediction(m, e, q, selected, pairs) if pairs else u.new_empty(0)
        )
        complement = []
        for i in ids:
            incident = [p for (a, b), p in zip(pairs, psi) if i in (a, b)]
            complement.append(
                torch.stack(incident).max().clamp_min(0)
                if incident
                else u.new_zeros(())
            )
        c = torch.stack(complement)
        w = self.weights(torch.cat((q, context_pool(m, selected), e)))
        # Inactive terms contribute neither score nor weight.
        mask = torch.tensor(
            [True, True, self.idar is not None, bool(pairs)], device=w.device
        )
        w = w.masked_fill(~mask, -1e9).softmax(0)
        s = (
            w[0] * normalize(u)
            + w[1] * normalize(rd)
            + w[2] * normalize(dep)
            + w[3] * normalize(c)
        )
        return u, s, pairs, psi

    def other_loss(self, ctx, oracle, m, e, q, selected, ids, s, u, targets, chosen):
        d, r = self.atdr.transitions(ctx, e)
        subset = [*selected, *chosen]
        physical = F.mse_loss(self.atdr.physical_head(d), ctx.p_next - ctx.p)
        dpp = self.atdr.dpp_loss(d, r, subset) / len(subset)
        monotonic = (s.softmax(0) * F.relu(-targets.detach())).sum()
        aux = physical + 0.1 * dpp + monotonic
        if self.idar is not None:
            # Only one chosen endpoint is needed for the supervised prefix;
            # include the first of a selected pair as context for the second.
            aux = aux + self.idar.auxiliary(
                ctx, oracle, m, e, q, subset[:-1], ids, s, targets, subset[-1]
            )
        return aux
