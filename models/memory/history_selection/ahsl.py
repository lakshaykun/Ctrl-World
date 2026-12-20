"""07. Adaptive History Sufficiency Learning."""

import torch
import torch.nn.functional as F
from models.memory.history_selection.common import (
    SelectorBase,
    Selection,
    mlp,
    context_pool,
    uncertainty,
    rank_terms,
    list_loss,
)


class AHSL(SelectorBase):
    def __init__(
        self,
        z_dim,
        a_dim,
        p_dim,
        d=64,
        cost=0.02,
        stop_threshold=0.5,
        rollout_seeds=(0, 1, 2, 3),
    ):
        super().__init__(z_dim, a_dim, p_dim, d)
        self.stop = mlp(2 * d + 2, d)
        self.cost, self.stop_threshold = cost, stop_threshold
        self.rollout_seeds = tuple(rollout_seeds)
        if len(self.rollout_seeds) < 2:
            raise ValueError("AHSL requires at least two rollouts")

    def stop_logit(self, m, q, selected, budget, unc):
        extra = torch.stack((unc.to(q), q.new_tensor(len(selected) / max(1, budget))))
        return self.stop(torch.cat((q, context_pool(m, selected), extra))).squeeze()

    def train_step(self, ctx, oracle, budget, *, teacher_forcing=False):
        m, e, q = self.encode(ctx)
        selected = []
        cap = min(max(0, budget), ctx.n)
        num = m.sum() * 0
        den = m.new_zeros(())
        extras = []
        while len(selected) < cap:
            ids = ctx.remaining(selected)
            s = self.scores(ctx, m, e, q, selected, ids)
            gains = oracle.gains(selected, ids)
            n, d = rank_terms(s, gains)
            num, den = num + n, den + d
            unc = uncertainty(
                oracle.predictor, ctx, selected, self.rollout_seeds, oracle.encoder
            )
            stop = self.stop_logit(m, q, selected, cap, unc)
            label = (gains.max() <= self.cost).to(stop)
            # BCE calibration + differentiable local expected objective:
            # E[L(S_next)+cost] - L(S), not an end-to-end policy gradient.
            expected_gain = (s.softmax(0) * gains.detach()).sum()
            expected_cost = (1 - stop.sigmoid()) * (self.cost - expected_gain)
            extras.append(
                list_loss(s, gains)
                + F.mse_loss(s, gains.detach())
                + F.binary_cross_entropy_with_logits(stop, label)
                + expected_cost
            )
            # Explore full prefixes even when stop=1, to supervise later states.
            selected.append(
                ids[int((gains if teacher_forcing else s.detach()).argmax())]
            )
        return num / (den + 1e-6) + (
            torch.stack(extras).mean() if extras else m.sum() * 0
        )

    @torch.no_grad()
    def select(self, ctx, budget, *, predictor, encoder=None, **kwargs):
        if isinstance(predictor, torch.nn.Module):
            predictor.eval()
        if isinstance(encoder, torch.nn.Module):
            encoder.eval()
        m, e, q = self.encode(ctx)
        selected = []
        cap = min(max(0, budget), ctx.n)
        while len(selected) < cap:
            unc = uncertainty(predictor, ctx, selected, self.rollout_seeds, encoder)
            prob = self.stop_logit(m, q, selected, cap, unc).sigmoid()
            stop = bool(prob >= self.stop_threshold)
            record = dict(
                stop_probability=prob.item(), stop=stop, uncertainty=unc.item()
            )
            if kwargs.get("trace") is not None:
                kwargs["trace"].append(record)
            if stop:
                break
            ids = ctx.remaining(selected)
            s = self.scores(ctx, m, e, q, selected, ids)
            record.update(ids=ids, scores=s.tolist())
            selected.append(ids[int(s.argmax())])
        return Selection(sorted(selected), selected)
