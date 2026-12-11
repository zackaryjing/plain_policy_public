"""Serializable affine normalization shared by training and rollout."""

from __future__ import annotations

from dataclasses import dataclass

import torch


@dataclass(frozen=True)
class AffineNormalizer:
    offset: torch.Tensor
    scale: torch.Tensor
    kind: str

    @classmethod
    def fit(
        cls, values: torch.Tensor, *, kind: str = "zscore", eps: float = 1e-4
    ) -> "AffineNormalizer":
        if values.ndim < 2:
            raise ValueError("values must have at least a sample and feature dimension")
        reduce_dims = tuple(range(values.ndim - 1))
        values = values.float()
        if kind == "zscore":
            offset = values.mean(dim=reduce_dims)
            scale = values.std(dim=reduce_dims).clamp_min(eps)
        elif kind == "minmax":
            low = values.amin(dim=reduce_dims)
            high = values.amax(dim=reduce_dims)
            offset = (low + high) / 2
            scale = ((high - low) / 2).clamp_min(eps)
        else:
            raise ValueError(f"unknown normalization kind {kind!r}")
        return cls(offset=offset, scale=scale, kind=kind)

    def normalize(self, values: torch.Tensor) -> torch.Tensor:
        return (values - self.offset.to(values)) / self.scale.to(values)

    def denormalize(self, values: torch.Tensor) -> torch.Tensor:
        return values * self.scale.to(values) + self.offset.to(values)

    def state_dict(self) -> dict[str, object]:
        return {
            "offset": self.offset.detach().cpu(),
            "scale": self.scale.detach().cpu(),
            "kind": self.kind,
        }

    @classmethod
    def from_state_dict(cls, state: dict[str, object]) -> "AffineNormalizer":
        return cls(
            offset=torch.as_tensor(state["offset"]).float(),
            scale=torch.as_tensor(state["scale"]).float(),
            kind=str(state["kind"]),
        )
