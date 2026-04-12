"""Spatial and entity state encoders.

The encoder transforms raw game state features into latent representations
consumed by the temporal core and action heads.

Components:
    SpatialEncoder: CNN over map feature planes (terrain, units, resources, fog).
        Input: (B, C, H, W) tensor where H, W are map grid dimensions.
        Output: (B, D) spatial embedding.

    EntityEncoder: Per-unit feature encoder with attention pooling.
        Input: (B, N, F) tensor where N is max units, F is per-unit features.
        Output: (B, D) entity embedding + (B, N, D) per-entity embeddings for pointer networks.
"""

import torch
import torch.nn as nn


class SpatialEncoder(nn.Module):
    """CNN encoder for map-level spatial features."""

    def __init__(self, in_channels: int, embed_dim: int = 256) -> None:
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(in_channels, 64, kernel_size=5, stride=2, padding=2),
            nn.ReLU(),
            nn.Conv2d(64, 128, kernel_size=3, stride=2, padding=1),
            nn.ReLU(),
            nn.Conv2d(128, embed_dim, kernel_size=3, stride=2, padding=1),
            nn.ReLU(),
            nn.AdaptiveAvgPool2d(1),
        )
        self.embed_dim = embed_dim

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.conv(x).flatten(1)  # (B, embed_dim)


class EntityEncoder(nn.Module):
    """Per-unit feature encoder with attention-based pooling."""

    def __init__(self, unit_features: int, embed_dim: int = 256, num_heads: int = 4) -> None:
        super().__init__()
        self.project = nn.Linear(unit_features, embed_dim)
        self.attention = nn.MultiheadAttention(embed_dim, num_heads, batch_first=True)
        self.query = nn.Parameter(torch.randn(1, 1, embed_dim))
        self.embed_dim = embed_dim

    def forward(self, x: torch.Tensor, mask: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Encode entity features.

        Args:
            x: (B, N, F) per-unit features.
            mask: (B, N) boolean mask, True for padding positions.

        Returns:
            pooled: (B, embed_dim) aggregated entity embedding.
            per_entity: (B, N, embed_dim) per-unit embeddings for action targeting.
        """
        per_entity = self.project(x)  # (B, N, D)
        query = self.query.expand(x.size(0), -1, -1)  # (B, 1, D)
        pooled, _ = self.attention(query, per_entity, per_entity, key_padding_mask=mask)
        return pooled.squeeze(1), per_entity
