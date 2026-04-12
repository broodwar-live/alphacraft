"""Full policy network — composes encoders, temporal core, and action heads."""

import torch
import torch.nn as nn

from .core import TemporalCore
from .encoder import EntityEncoder, SpatialEncoder
from .heads import MacroHead, MicroHead, ValueHead


class AlphacraftPolicy(nn.Module):
    """Complete policy network for StarCraft: Brood War.

    Processes spatial map features, per-unit entity features, and scalar
    game state through encoders and a temporal backbone, then produces
    macro/micro action distributions and a value estimate.
    """

    def __init__(
        self,
        spatial_channels: int = 32,
        unit_features: int = 64,
        scalar_features: int = 16,
        embed_dim: int = 256,
        num_macro_actions: int = 128,
        num_micro_commands: int = 16,
        map_size: int = 64,
        temporal_window: int = 128,
    ) -> None:
        super().__init__()

        self.spatial_encoder = SpatialEncoder(spatial_channels, embed_dim)
        self.entity_encoder = EntityEncoder(unit_features, embed_dim)
        self.scalar_project = nn.Linear(scalar_features, embed_dim)

        # Fuse spatial + entity + scalar into single embedding
        self.fusion = nn.Linear(embed_dim * 3, embed_dim)

        self.core = TemporalCore(embed_dim, max_seq_len=temporal_window)

        self.macro_head = MacroHead(embed_dim, num_macro_actions)
        self.micro_head = MicroHead(embed_dim, num_micro_commands, map_size)
        self.value_head = ValueHead(embed_dim)

    def encode_state(
        self,
        spatial: torch.Tensor,
        entities: torch.Tensor,
        entity_mask: torch.Tensor,
        scalars: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Encode a single game state into a fused embedding.

        Returns:
            state_embed: (B, D) fused state embedding.
            entity_embeds: (B, N, D) per-entity embeddings for pointer targeting.
        """
        spatial_embed = self.spatial_encoder(spatial)
        entity_pooled, entity_embeds = self.entity_encoder(entities, entity_mask)
        scalar_embed = self.scalar_project(scalars)

        fused = torch.cat([spatial_embed, entity_pooled, scalar_embed], dim=-1)
        state_embed = self.fusion(fused)

        return state_embed, entity_embeds

    def forward(
        self,
        state_sequence: torch.Tensor,
        current_entities: torch.Tensor,
    ) -> dict[str, torch.Tensor]:
        """Full forward pass over a sequence of pre-encoded states.

        Args:
            state_sequence: (B, T, D) sequence of fused state embeddings.
            current_entities: (B, N, D) entity embeddings from the latest frame.

        Returns:
            Dictionary containing macro logits, micro logits, and value estimate.
        """
        core_out = self.core(state_sequence)  # (B, D)

        macro_logits = self.macro_head(core_out)
        micro_logits = self.micro_head(core_out, current_entities)
        value = self.value_head(core_out)

        return {
            "macro": macro_logits,
            "micro": micro_logits,
            "value": value,
        }
