"""Tensor contracts shared by data, backbones, action heads, and rollout."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Mapping

import torch


def _require_bool_mask(mask: torch.Tensor, shape: tuple[int, ...], name: str) -> None:
    if mask.dtype is not torch.bool:
        raise TypeError(f"{name} must be bool, got {mask.dtype}")
    if tuple(mask.shape) != shape:
        raise ValueError(f"{name} has shape {tuple(mask.shape)}, expected {shape}")


@dataclass(frozen=True)
class ObservationBatch:
    """Canonical policy input.

    RGB keeps time and camera axes explicit: ``[B, T, V, C, H, W]``.  A Wan adapter may
    concatenate views spatially, but that choice belongs to the adapter and is never hidden
    in the dataset.
    """

    rgb: torch.Tensor
    proprio: torch.Tensor | None = None
    text_tokens: torch.Tensor | None = None
    text_mask: torch.Tensor | None = None
    # Training-only targets. They are carried through the backbone's single DDP
    # forward, but never exposed to the action decoder or rollout code.
    future_rgb: torch.Tensor | None = None  # [B,F,V,C,H,W]

    def validate(self) -> "ObservationBatch":
        if self.rgb.ndim != 6:
            raise ValueError(f"rgb must be [B,T,V,C,H,W], got {tuple(self.rgb.shape)}")
        if self.rgb.shape[3] != 3:
            raise ValueError(f"rgb channel dimension must be 3, got {self.rgb.shape[3]}")
        batch = self.rgb.shape[0]
        if self.proprio is not None:
            if self.proprio.ndim != 2 or self.proprio.shape[0] != batch:
                raise ValueError("proprio must be [B,P] with the same batch as rgb")
        if self.text_tokens is not None:
            if self.text_tokens.ndim != 3 or self.text_tokens.shape[0] != batch:
                raise ValueError("text_tokens must be [B,L,D] with the same batch as rgb")
            if self.text_mask is not None:
                _require_bool_mask(
                    self.text_mask,
                    (batch, self.text_tokens.shape[1]),
                    "text_mask",
                )
        elif self.text_mask is not None:
            raise ValueError("text_mask was supplied without text_tokens")
        if self.future_rgb is not None:
            if self.future_rgb.ndim != 6:
                raise ValueError("future_rgb must be [B,F,V,C,H,W]")
            if self.future_rgb.shape[0] != batch:
                raise ValueError("future_rgb must have the same batch as rgb")
            if self.future_rgb.shape[1] <= 0:
                raise ValueError("future_rgb must contain at least one frame")
            if self.future_rgb.shape[2] != self.rgb.shape[2]:
                raise ValueError("future_rgb must have the same views as rgb")
            if self.future_rgb.shape[3] != 3:
                raise ValueError("future_rgb channel dimension must be 3")
        return self


@dataclass(frozen=True)
class BackboneOutput:
    """Backbone features before experiment-specific selection or bottlenecking."""

    final_tokens: torch.Tensor
    final_mask: torch.Tensor | None = None
    layer_tokens: Mapping[int, torch.Tensor] = field(default_factory=dict)
    view_count: int | None = None
    token_grid: tuple[int, int, int] | None = None
    auxiliary_losses: Mapping[str, torch.Tensor] = field(default_factory=dict)

    def validate(self) -> "BackboneOutput":
        if self.final_tokens.ndim != 3:
            raise ValueError(
                f"final_tokens must be [B,N,D], got {tuple(self.final_tokens.shape)}"
            )
        batch, tokens, width = self.final_tokens.shape
        if tokens <= 0 or width <= 0:
            raise ValueError("final_tokens must contain at least one token and feature")
        if self.final_mask is not None:
            _require_bool_mask(self.final_mask, (batch, tokens), "final_mask")
        for layer, value in self.layer_tokens.items():
            if not isinstance(layer, int):
                raise TypeError(f"layer_tokens keys must be int, got {type(layer)}")
            if value.ndim != 3 or value.shape[0] != batch:
                raise ValueError(
                    f"layer {layer} tokens must be [B,N,D] with batch {batch}, "
                    f"got {tuple(value.shape)}"
                )
        if self.view_count is not None and self.view_count <= 0:
            raise ValueError("view_count must be positive")
        if self.token_grid is not None:
            if len(self.token_grid) != 3 or any(size <= 0 for size in self.token_grid):
                raise ValueError("token_grid must contain positive (time, height, width)")
            if self.view_count is not None:
                expected_tokens = self.view_count
                for size in self.token_grid:
                    expected_tokens *= size
                if tokens != expected_tokens:
                    raise ValueError(
                        f"got {tokens} tokens, expected view_count * token_grid = "
                        f"{expected_tokens}"
                    )
        for name, loss in self.auxiliary_losses.items():
            if not isinstance(name, str):
                raise TypeError("auxiliary loss names must be strings")
            if not isinstance(loss, torch.Tensor) or loss.ndim != 0:
                raise ValueError(f"auxiliary loss {name!r} must be a scalar tensor")
        return self
