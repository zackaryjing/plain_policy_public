"""Deterministic ACT-style action decoder.

This is intentionally a conventional baseline, not the proposed world model. Distinct
learned temporal queries directly cross-attend to visual/text/proprio tokens and regress an
action chunk in one forward pass.
"""

from __future__ import annotations

import torch
import torch.nn as nn

from plain_policy.config import ACTDecoderConfig
from plain_policy.contracts import BackboneOutput


class LearnedQueryVisualPooler(nn.Module):
    """Compress one dense Wan layer into a small set of distinct visual slots."""

    def __init__(self, width: int, queries: int, slots: int, heads: int) -> None:
        super().__init__()
        self.queries = int(queries)
        self.slots = int(slots)
        self.input_norm = nn.LayerNorm(width)
        self.query_tokens = nn.Parameter(torch.randn(queries, width) * 0.02)
        self.attention = nn.MultiheadAttention(width, heads, batch_first=True)
        # A dense, non-symmetric merge lets each retained slot specialize while
        # still using more cross-attention queries than the ACT ultimately sees.
        self.merge_logits = nn.Parameter(torch.randn(slots, queries) * 0.02)
        self.output_norm = nn.LayerNorm(width)

    def forward(
        self,
        tokens: torch.Tensor,
        valid: torch.Tensor,
        *,
        query_condition: torch.Tensor | None = None,
    ) -> torch.Tensor:
        if tokens.ndim != 3:
            raise ValueError("pooling tokens must be [B,N,D]")
        if valid.dtype is not torch.bool or tuple(valid.shape) != tuple(tokens.shape[:2]):
            raise ValueError("pooling validity mask must be bool [B,N]")
        batch = tokens.shape[0]
        queries = self.query_tokens.unsqueeze(0).expand(batch, -1, -1)
        if query_condition is not None:
            if tuple(query_condition.shape) != (batch, tokens.shape[-1]):
                raise ValueError("pooling query condition must be [B,D]")
            queries = queries + query_condition.unsqueeze(1)
        attended, _ = self.attention(
            queries,
            self.input_norm(tokens),
            self.input_norm(tokens),
            key_padding_mask=~valid,
            need_weights=False,
        )
        weights = self.merge_logits.softmax(dim=-1)
        retained = torch.einsum("mq,bqd->bmd", weights, attended)
        return self.output_norm(retained)


class ACTActionDecoder(nn.Module):
    def __init__(self, config: ACTDecoderConfig):
        super().__init__()
        self.config = config.validate()
        cfg = self.config
        self.visual_proj = nn.Linear(cfg.visual_dim, cfg.model_dim)
        self.visual_type = nn.Parameter(torch.zeros(1, 1, cfg.model_dim))
        geometry_dim = (
            cfg.visual_dim if cfg.visual_pooling == "learned_query" else cfg.model_dim
        )
        if cfg.use_spatial_tokens:
            # Explicit geometry for the action interface. Zero initialization keeps
            # legacy checkpoints function-preserving when this path is enabled.
            self.spatial_proj = nn.Linear(3, geometry_dim)
            self.camera_type = nn.Embedding(4, geometry_dim)
            nn.init.zeros_(self.spatial_proj.weight)
            nn.init.zeros_(self.spatial_proj.bias)
            nn.init.zeros_(self.camera_type.weight)
        else:
            self.spatial_proj = None
            self.camera_type = None
        # Each selected layer supplies full spatial tokens, not a global average.
        # The final-layer visual memory queries each layer through a residual reader.
        # Zero gates preserve a legacy decoder exactly before the readers learn.
        self.layer_proj = nn.ModuleDict({
            str(layer): nn.Linear(cfg.visual_dim, cfg.model_dim)
            for layer in cfg.extra_feature_layers
        })
        self.layer_type = nn.ParameterDict({
            str(layer): nn.Parameter(torch.zeros(1, 1, cfg.model_dim))
            for layer in cfg.extra_feature_layers
        })
        self.layer_gates = nn.ParameterDict()
        if cfg.visual_pooling == "none":
            self.layer_gates.update({
                str(layer): nn.Parameter(torch.zeros(()))
                for layer in cfg.extra_feature_layers
            })
        self.visual_poolers = nn.ModuleDict()
        self.pool_text_proj = None
        if cfg.visual_pooling == "learned_query":
            keys = ("final", *(str(layer) for layer in cfg.extra_feature_layers))
            self.visual_poolers.update({
                key: LearnedQueryVisualPooler(
                    cfg.visual_dim,
                    cfg.pooling_queries,
                    cfg.pooling_slots,
                    cfg.pooling_heads,
                )
                for key in keys
            })
            if cfg.pooling_text_conditioned:
                self.pool_text_proj = nn.Sequential(
                    nn.LayerNorm(cfg.text_dim),
                    nn.Linear(cfg.text_dim, cfg.visual_dim),
                )
                nn.init.zeros_(self.pool_text_proj[-1].weight)
                nn.init.zeros_(self.pool_text_proj[-1].bias)
        self.text_proj = nn.Linear(cfg.text_dim, cfg.model_dim) if cfg.text_dim else None
        self.text_type = (
            nn.Parameter(torch.zeros(1, 1, cfg.model_dim)) if cfg.text_dim else None
        )
        self.task_residual_proj = None
        if cfg.text_dim and cfg.text_fusion == "residual_query":
            self.task_residual_proj = nn.Linear(cfg.text_dim, cfg.model_dim)
            # This path must start as the proven visual/proprio policy.  The task
            # adapter is learned as a residual instead of perturbing it at step 0.
            nn.init.zeros_(self.task_residual_proj.weight)
            nn.init.zeros_(self.task_residual_proj.bias)
        self.proprio_proj = (
            nn.Linear(cfg.proprio_dim, cfg.model_dim) if cfg.proprio_dim else None
        )
        self.proprio_type = (
            nn.Parameter(torch.zeros(1, 1, cfg.model_dim)) if cfg.proprio_dim else None
        )
        self.action_queries = nn.Parameter(torch.randn(cfg.horizon, cfg.model_dim) * 0.02)
        layer = nn.TransformerDecoderLayer(
            d_model=cfg.model_dim,
            nhead=cfg.heads,
            dim_feedforward=cfg.ff_dim,
            dropout=cfg.dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.decoder = nn.TransformerDecoder(layer, num_layers=cfg.layers)
        self.output_norm = nn.LayerNorm(cfg.model_dim)
        self.output = nn.Linear(cfg.model_dim, cfg.action_dim)

    def _geometry(self, features: BackboneOutput, *, device: torch.device) -> torch.Tensor | float:
        if self.spatial_proj is None:
            return 0.0
        if features.view_count is None or features.token_grid is None:
            raise ValueError("spatial token conditioning requires view_count and token_grid")
        views = int(features.view_count)
        time, height, width = (int(value) for value in features.token_grid)
        tokens_per_view = time * height * width
        if views > self.camera_type.num_embeddings:
            raise ValueError(f"at most {self.camera_type.num_embeddings} cameras are supported")
        if features.final_tokens.shape[1] != views * tokens_per_view:
            raise ValueError("visual token count does not match BackboneOutput geometry")
        dtype = self.spatial_proj.weight.dtype
        camera = torch.arange(views, device=device).repeat_interleave(tokens_per_view)
        grid = torch.stack(
            torch.meshgrid(
                torch.linspace(-1.0, 1.0, time, device=device, dtype=dtype),
                torch.linspace(-1.0, 1.0, height, device=device, dtype=dtype),
                torch.linspace(-1.0, 1.0, width, device=device, dtype=dtype),
                indexing="ij",
            ),
            dim=-1,
        ).reshape(tokens_per_view, 3).repeat(views, 1)
        return self.spatial_proj(grid).unsqueeze(0) + self.camera_type(camera).unsqueeze(0)

    def _validated_text(
        self,
        text_tokens: torch.Tensor | None,
        text_mask: torch.Tensor | None,
        *,
        batch: int,
        device: torch.device,
    ) -> tuple[torch.Tensor | None, torch.Tensor | None, torch.Tensor | None]:
        if self.text_proj is None:
            if text_tokens is not None or text_mask is not None:
                raise ValueError("text was supplied to a decoder configured with text_dim=0")
            return None, None, None
        if text_tokens is None:
            raise ValueError("decoder was configured with text_dim but got no text_tokens")
        if text_tokens.ndim != 3 or text_tokens.shape[0] != batch \
                or text_tokens.shape[2] != self.config.text_dim:
            raise ValueError(
                f"text_tokens must be [B,L,{self.config.text_dim}], "
                f"got {tuple(text_tokens.shape)}"
            )
        if text_mask is None:
            text_mask = torch.ones(
                batch, text_tokens.shape[1], dtype=torch.bool, device=device
            )
        elif text_mask.dtype is not torch.bool or tuple(text_mask.shape) != (
            batch,
            text_tokens.shape[1],
        ):
            raise ValueError("text_mask must be bool [B,L]")
        text_tokens = text_tokens.to(device=device, dtype=self.text_proj.weight.dtype)
        text_mask = text_mask.to(device=device)
        weights = text_mask.to(text_tokens).unsqueeze(-1)
        pooled = (text_tokens * weights).sum(dim=1) / weights.sum(dim=1).clamp_min(1.0)
        return text_tokens, text_mask, pooled

    def _memory(
        self,
        features: BackboneOutput,
        proprio: torch.Tensor | None,
        text_tokens: torch.Tensor | None,
        text_mask: torch.Tensor | None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        features.validate()
        batch = features.final_tokens.shape[0]
        device = features.final_tokens.device
        text_tokens, text_mask, pooled_text = self._validated_text(
            text_tokens, text_mask, batch=batch, device=device
        )
        geometry = self._geometry(features, device=device)
        valid_visual = (
            features.final_mask if features.final_mask is not None
            else torch.ones(
                batch, features.final_tokens.shape[1], dtype=torch.bool, device=device
            )
        )

        if self.config.visual_pooling == "learned_query":
            query_condition = (
                self.pool_text_proj(pooled_text) if self.pool_text_proj is not None else None
            )
            memories = []
            for layer in self.config.extra_feature_layers:
                key = str(layer)
                if layer not in features.layer_tokens:
                    raise ValueError(f"missing action-expert feature layer {layer}")
                tokens = features.layer_tokens[layer]
                if tokens.shape != features.final_tokens.shape:
                    raise ValueError("action-expert layers must share the final token geometry")
                pooled = self.visual_poolers[key](
                    tokens + geometry, valid_visual, query_condition=query_condition
                )
                memories.append(self.layer_proj[key](pooled) + self.layer_type[key])
            final_pooled = self.visual_poolers["final"](
                features.final_tokens + geometry,
                valid_visual,
                query_condition=query_condition,
            )
            memories.append(self.visual_proj(final_pooled) + self.visual_type)
            visual = torch.cat(memories, dim=1)
            valid_visual = torch.ones(
                batch, visual.shape[1], dtype=torch.bool, device=visual.device
            )
        else:
            visual = self.visual_proj(features.final_tokens) + self.visual_type + geometry
            for layer in self.config.extra_feature_layers:
                key = str(layer)
                if layer not in features.layer_tokens:
                    raise ValueError(f"missing action-expert feature layer {layer}")
                tokens = features.layer_tokens[layer]
                if tokens.shape != features.final_tokens.shape:
                    raise ValueError("action-expert layers must share the final token geometry")
                layer_memory = self.layer_proj[key](tokens) + geometry + self.layer_type[key]
                visual = visual + self.layer_gates[key].tanh() * layer_memory

        parts = [visual]
        masks = [valid_visual]

        if self.proprio_proj is not None:
            if proprio is None:
                raise ValueError("decoder was configured with proprio_dim but got no proprio")
            if tuple(proprio.shape) != (batch, self.config.proprio_dim):
                raise ValueError(
                    f"proprio has shape {tuple(proprio.shape)}, expected "
                    f"({batch}, {self.config.proprio_dim})"
                )
            parts.append(self.proprio_proj(proprio).unsqueeze(1) + self.proprio_type)
            masks.append(torch.ones(batch, 1, dtype=torch.bool, device=visual.device))
        elif proprio is not None:
            raise ValueError("proprio was supplied to a decoder configured with proprio_dim=0")

        if self.text_proj is not None:
            if self.config.text_fusion == "memory":
                parts.append(self.text_proj(text_tokens) + self.text_type)
                masks.append(text_mask)

        return torch.cat(parts, dim=1), torch.cat(masks, dim=1)

    def load_initial_state(self, state: dict[str, torch.Tensor]) -> None:
        """Strictly migrate an old ACT head, permitting only new interface parameters."""
        new_prefixes = (
            "spatial_proj.", "camera_type.", "layer_proj.", "layer_type.", "layer_gates.",
            "text_proj.", "text_type", "task_residual_proj.", "visual_poolers.",
            "pool_text_proj.",
        )
        expected = self.state_dict()
        allowed_missing = {key for key in expected if key not in state and key.startswith(new_prefixes)}
        loaded = self.load_state_dict(state, strict=False)
        if set(loaded.missing_keys) != allowed_missing or loaded.unexpected_keys:
            raise ValueError(
                f"initial ACT checkpoint mismatch: missing={loaded.missing_keys}, "
                f"unexpected={loaded.unexpected_keys}"
            )

    def forward(
        self,
        features: BackboneOutput,
        *,
        proprio: torch.Tensor | None = None,
        text_tokens: torch.Tensor | None = None,
        text_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        memory, valid = self._memory(features, proprio, text_tokens, text_mask)
        queries = self.action_queries.unsqueeze(0).expand(memory.shape[0], -1, -1)
        if self.task_residual_proj is not None:
            _, _, pooled = self._validated_text(
                text_tokens,
                text_mask,
                batch=memory.shape[0],
                device=queries.device,
            )
            pooled = pooled.to(
                device=queries.device, dtype=self.task_residual_proj.weight.dtype
            )
            queries = queries + self.task_residual_proj(pooled).unsqueeze(1)
        decoded = self.decoder(
            tgt=queries,
            memory=memory,
            memory_key_padding_mask=~valid,
        )
        return self.output(self.output_norm(decoded))
