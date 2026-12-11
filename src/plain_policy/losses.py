"""Action objectives with explicit, tested reduction semantics."""

from __future__ import annotations

import torch
import torch.nn.functional as F


def action_regression_loss(
    prediction: torch.Tensor,
    target: torch.Tensor,
    *,
    valid: torch.Tensor | None = None,
    temporal_weights: torch.Tensor | None = None,
    dimension_weights: torch.Tensor | None = None,
    kind: str = "smooth_l1",
) -> torch.Tensor:
    """Mean scalar error over batch, valid timesteps, and action dimensions.

    Float ``valid`` masks are allowed, making the same function usable for padded chunks
    and temporal weighting without changing the loss scale with batch size or action width.
    """

    if prediction.shape != target.shape or prediction.ndim != 3:
        raise ValueError(
            f"prediction and target must share [B,H,A], got "
            f"{tuple(prediction.shape)} and {tuple(target.shape)}"
        )
    if kind == "mse":
        error = (prediction - target).square()
    elif kind == "l1":
        error = (prediction - target).abs()
    elif kind == "smooth_l1":
        error = F.smooth_l1_loss(prediction, target, reduction="none")
    else:
        raise ValueError(f"unknown action loss {kind!r}")

    batch, horizon, action_dim = prediction.shape
    weights = prediction.new_ones(batch, horizon)
    if valid is not None:
        if tuple(valid.shape) != (batch, horizon):
            raise ValueError(f"valid must be {(batch, horizon)}, got {tuple(valid.shape)}")
        weights = weights * valid.to(device=prediction.device, dtype=prediction.dtype)
    if temporal_weights is not None:
        if tuple(temporal_weights.shape) != (horizon,):
            raise ValueError(
                f"temporal_weights must be {(horizon,)}, got {tuple(temporal_weights.shape)}"
            )
        weights = weights * temporal_weights.to(
            device=prediction.device, dtype=prediction.dtype
        ).view(1, horizon)
    action_weights = prediction.new_ones(action_dim)
    if dimension_weights is not None:
        if tuple(dimension_weights.shape) != (action_dim,):
            raise ValueError(
                f"dimension_weights must be {(action_dim,)}, got "
                f"{tuple(dimension_weights.shape)}"
            )
        action_weights = dimension_weights.to(
            device=prediction.device, dtype=prediction.dtype
        )
    denom = weights.sum().clamp_min(1.0) * action_weights.sum().clamp_min(1.0)
    return (error * weights.unsqueeze(-1) * action_weights.view(1, 1, -1)).sum() / denom
