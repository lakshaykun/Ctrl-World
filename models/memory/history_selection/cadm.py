"""04. Counterfactual Action-Discriminative Memory."""

from models.memory.history_selection.common import SelectorBase


class CADM(SelectorBase):
    def objective(self, oracle, selected):
        # Train the utility regressor against discriminability rather than
        # reconstruction: L_CA(S) - L_CA(S+i). The alternative labels are
        # present only in the oracle. Inference uses the planned actions.
        return oracle.cadm_loss(selected)
