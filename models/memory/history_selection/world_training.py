"""Optional diffusion-world-model training term from PDF Section 4.

The selector is trained with detached teacher targets; call this function
separately for a trainable world model. Hard memory selection does not provide
a differentiable gradient to the retrieval policy.
"""

import torch
from torch import Tensor
from models.memory.history_selection.common import selected_memory


def diffusion_denoising_loss(
    denoiser, ctx, target: Tensor, selected, alpha_bar: Tensor, *, generator=None
):
    """One-example epsilon-prediction loss.

    denoiser(noisy_future, timestep, current, actions, selected_memory)
    must return the same shape as target [H,...]. alpha_bar [T] contains
    the diffusion schedule's cumulative product of alphas, not betas.
    Use the real backbone's training objective if it is not epsilon-based.
    """
    if alpha_bar.ndim != 1 or not alpha_bar.numel():
        raise ValueError("alpha_bar must be a non-empty [T] tensor")
    if not ((alpha_bar >= 0) & (alpha_bar <= 1)).all():
        raise ValueError("alpha_bar must lie in [0,1]")
    alpha_bar = alpha_bar.to(target)
    step = torch.randint(
        0, len(alpha_bar), (), device=target.device, generator=generator
    )
    noise = torch.randn(
        target.shape, device=target.device, dtype=target.dtype, generator=generator
    )
    ab = alpha_bar[step]
    noisy = ab.sqrt() * target + (1 - ab).sqrt() * noise
    memory = selected_memory(ctx, selected.indices, selected.state_validity)
    predicted_noise = denoiser(noisy, step, ctx.current, ctx.actions, memory)
    if predicted_noise.shape != target.shape:
        raise ValueError("denoiser must return same shape as target")
    return (predicted_noise - noise).square().mean()
