from models.memory.history_selection.common import (
    History,
    Oracle,
    Selection,
    Predictor,
    selected_memory,
)
from models.memory.history_selection.srhs import SRHS
from models.memory.history_selection.idar import IDAR
from models.memory.history_selection.atdr import ATDR
from models.memory.history_selection.cadm import CADM
from models.memory.history_selection.cmsl import CMSL
from models.memory.history_selection.phhs import PHHS
from models.memory.history_selection.ahsl import AHSL
from models.memory.history_selection.simr import SIMR
from models.memory.history_selection.unified import UnifiedSelector

from models.memory.history_selection.world_training import diffusion_denoising_loss

__all__ = [
    "History",
    "Oracle",
    "Selection",
    "Predictor",
    "selected_memory",
    "diffusion_denoising_loss",
    "METHODS",
    "AHSL",
    "ATDR",
    "CADM",
    "CMSL",
    "IDAR",
    "PHHS",
    "SIMR",
    "SRHS",
    "UnifiedSelector",
]

METHODS = {
    "srhs": SRHS,
    "idar": IDAR,
    "atdr": ATDR,
    "cadm": CADM,
    "cmsl": CMSL,
    "phhs": PHHS,
    "ahsl": AHSL,
    "simr": SIMR,
    "unified": UnifiedSelector,
}
