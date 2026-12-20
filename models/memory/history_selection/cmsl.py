"""05. Complementary Memory Synergy Learning."""

from itertools import combinations
import torch
import torch.nn.functional as F
from models.memory.history_selection.common import (
    SelectorBase,
    Selection,
    mlp,
    context_pool,
    rank_terms,
    rank_loss,
    list_loss,
)


class CMSL(SelectorBase):
    def __init__(self, z_dim, a_dim, p_dim, d=64, shortlist=8):
        super().__init__(z_dim, a_dim, p_dim, d)
        if shortlist < 2:
            raise ValueError("shortlist must be >=2")
        self.shortlist = shortlist
        self.synergy_head = mlp(5 * d, d)

    def pair_prediction(self, m, e, q, selected, pairs):
        i, j = zip(*pairs)
        a, b = m[list(i)], m[list(j)]
        c = context_pool(m, selected)
        shared = torch.cat((q, c, e)).expand(len(pairs), -1)
        # Symmetric by construction: sum and absolute difference.
        return self.synergy_head(torch.cat((a + b, (a - b).abs(), shared), -1)).squeeze(
            -1
        )

    def candidate_pairs(self, ids, priority, slots):
        if slots < 2 or len(ids) < 2:
            return []
        top = priority.detach().topk(min(self.shortlist, len(ids))).indices.tolist()
        return list(combinations([ids[t] for t in top], 2))

    def considered(self, ctx, m, e, q, selected, ids, slots):
        u = self.utility(m, e, q, selected, ids)
        pairs = self.candidate_pairs(ids, u, slots)
        psi = (
            self.pair_prediction(m, e, q, selected, pairs) if pairs else u.new_empty(0)
        )
        s = u
        return u, s, pairs, psi

    @staticmethod
    def joint(ids, u, pairs, psi):
        lookup = {i: k for k, i in enumerate(ids)}
        return (
            torch.stack(
                [u[lookup[i]] + u[lookup[j]] + p for (i, j), p in zip(pairs, psi)]
            )
            if pairs
            else u.new_empty(0)
        )

    def decide(self, ids, s, u, pairs, psi):
        chosen = [ids[int(s.detach().argmax())]]
        if pairs:
            joint = self.joint(ids, u, pairs, psi)
            j = int(joint.detach().argmax())
            # Compare expected gain per slot; positive synergy can rescue weak
            # singletons. Pair ranking itself compares only equal-cost pairs.
            if bool((psi[j].detach() > 0) & (joint[j].detach() / 2 > u.detach().max())):
                chosen = list(pairs[j])
        return chosen

    def other_loss(self, ctx, oracle, m, e, q, selected, ids, s, u, targets, chosen):
        return s.sum() * 0

    def train_step(self, ctx, oracle, budget, *, teacher_forcing=False):
        m, e, q = self.encode(ctx)
        selected = []
        rank_num = m.sum() * 0
        rank_den = m.new_zeros(())
        extras = []
        cap = min(max(0, budget), ctx.n)
        while len(selected) < cap:
            ids = ctx.remaining(selected)
            u, s, pairs, psi = self.considered(
                ctx, m, e, q, selected, ids, cap - len(selected)
            )
            target = oracle.gains(selected, ids)
            num, den = rank_terms(s, target)
            rank_num, rank_den = rank_num + num, rank_den + den
            loss = list_loss(s, target) + F.mse_loss(u, target.detach())
            if pairs:
                tgt_psi = oracle.synergy(selected, pairs)
                joint = self.joint(ids, u, pairs, psi)
                joint_target = self.joint(ids, target, pairs, tgt_psi)
                loss = (
                    loss
                    + F.mse_loss(psi, tgt_psi.detach())
                    + rank_loss(joint, joint_target)
                )
            if teacher_forcing:
                chosen = self.decide(
                    ids, target, target, pairs, tgt_psi if pairs else psi
                )
            else:
                chosen = self.decide(ids, s, u, pairs, psi)
            loss = loss + self.other_loss(
                ctx, oracle, m, e, q, selected, ids, s, u, target, chosen
            )
            extras.append(loss)
            selected.extend(chosen)
            q = self.update(q, m, chosen)
        return rank_num / (rank_den + 1e-6) + (
            torch.stack(extras).mean() if extras else m.sum() * 0
        )

    @torch.no_grad()
    def select(self, ctx, budget, **kwargs):
        m, e, q = self.encode(ctx)
        selected = []
        cap = min(max(0, budget), ctx.n)
        while len(selected) < cap:
            ids = ctx.remaining(selected)
            u, s, pairs, psi = self.considered(
                ctx, m, e, q, selected, ids, cap - len(selected)
            )
            if kwargs.get("trace") is not None:
                kwargs["trace"].append(
                    dict(
                        ids=ids,
                        scores=s.tolist(),
                        utility=u.tolist(),
                        pairs=pairs,
                        synergy=psi.tolist(),
                    )
                )
            chosen = self.decide(ids, s, u, pairs, psi)
            selected.extend(chosen)
            q = self.update(q, m, chosen)
        return Selection(sorted(selected), selected)
