"""Small typed configs for the model components."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class ACTDecoderConfig:
    visual_dim: int
    action_dim: int = 7
    horizon: int = 16
    model_dim: int = 512
    layers: int = 4
    heads: int = 8
    ff_dim: int = 2048
    dropout: float = 0.0
    proprio_dim: int = 0
    text_dim: int = 0
    text_fusion: str = "memory"
    use_spatial_tokens: bool = False
    extra_feature_layers: tuple[int, ...] = ()
    visual_pooling: str = "none"
    pooling_queries: int = 16
    pooling_slots: int = 4
    pooling_heads: int = 8
    pooling_text_conditioned: bool = False

    def validate(self) -> "ACTDecoderConfig":
        positive = {
            "visual_dim": self.visual_dim,
            "action_dim": self.action_dim,
            "horizon": self.horizon,
            "model_dim": self.model_dim,
            "layers": self.layers,
            "heads": self.heads,
            "ff_dim": self.ff_dim,
        }
        bad = {name: value for name, value in positive.items() if value <= 0}
        if bad:
            raise ValueError(f"decoder dimensions must be positive, got {bad}")
        if self.model_dim % self.heads:
            raise ValueError(
                f"model_dim {self.model_dim} must be divisible by heads {self.heads}"
            )
        if self.dropout < 0 or self.dropout >= 1:
            raise ValueError(f"dropout must be in [0,1), got {self.dropout}")
        if self.proprio_dim < 0 or self.text_dim < 0:
            raise ValueError("conditioning dimensions cannot be negative")
        if self.text_fusion not in ("memory", "residual_query"):
            raise ValueError(
                "text_fusion must be 'memory' or 'residual_query', "
                f"got {self.text_fusion!r}"
            )
        if self.text_dim == 0 and self.text_fusion != "memory":
            raise ValueError("text_fusion requires text_dim > 0")
        if any(not isinstance(layer, int) or layer < 0 for layer in self.extra_feature_layers):
            raise ValueError("extra_feature_layers must contain non-negative layer indices")
        if len(set(self.extra_feature_layers)) != len(self.extra_feature_layers):
            raise ValueError("extra_feature_layers must be unique")
        if self.visual_pooling not in ("none", "learned_query"):
            raise ValueError(
                "visual_pooling must be 'none' or 'learned_query', "
                f"got {self.visual_pooling!r}"
            )
        pooling_dimensions = {
            "pooling_queries": self.pooling_queries,
            "pooling_slots": self.pooling_slots,
            "pooling_heads": self.pooling_heads,
        }
        if any(value <= 0 for value in pooling_dimensions.values()):
            raise ValueError(f"pooling dimensions must be positive, got {pooling_dimensions}")
        if self.pooling_slots > self.pooling_queries:
            raise ValueError("pooling_slots cannot exceed pooling_queries")
        if self.visual_pooling == "learned_query" and self.visual_dim % self.pooling_heads:
            raise ValueError(
                f"visual_dim {self.visual_dim} must be divisible by pooling_heads "
                f"{self.pooling_heads}"
            )
        if self.pooling_text_conditioned and self.visual_pooling != "learned_query":
            raise ValueError("pooling_text_conditioned requires learned_query pooling")
        if self.pooling_text_conditioned and self.text_dim == 0:
            raise ValueError("pooling_text_conditioned requires text_dim > 0")
        return self
