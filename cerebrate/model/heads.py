"""Action and value heads.

The model outputs a hierarchical action through specialized heads:
    - MacroHead: strategic decisions (build, research, expand)
    - MicroHead: tactical unit commands (move, attack, ability)
    - ValueHead: predicted win probability (for RL advantage estimation)
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class MacroHead(nn.Module):
    """Strategic decision head — what to build, research, or produce.

    Outputs a categorical distribution over macro actions.
    Action space includes: build structure, train unit, research tech,
    upgrade, expand, set rally, adjust workers, no-op.
    """

    def __init__(self, embed_dim: int = 256, num_actions: int = 128) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(embed_dim, embed_dim),
            nn.ReLU(),
            nn.Linear(embed_dim, num_actions),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Return action logits (B, num_actions)."""
        return self.net(x)


class MicroHead(nn.Module):
    """Tactical unit control head.

    For each selected unit group, outputs:
        - Command type (move, attack, ability, hold, retreat)
        - Target position (discretized map location)
        - Target unit (pointer into entity list, for attack/ability targeting)
    """

    def __init__(
        self,
        embed_dim: int = 256,
        num_commands: int = 16,
        map_size: int = 64,
    ) -> None:
        super().__init__()
        self.command_head = nn.Linear(embed_dim, num_commands)
        self.position_head = nn.Linear(embed_dim, map_size * map_size)
        self.target_key = nn.Linear(embed_dim, embed_dim)
        self.map_size = map_size

    def forward(
        self,
        x: torch.Tensor,
        entity_embeddings: torch.Tensor,
    ) -> dict[str, torch.Tensor]:
        """Produce micro action outputs.

        Args:
            x: (B, D) current state embedding.
            entity_embeddings: (B, N, D) per-entity embeddings for pointer targeting.

        Returns:
            Dictionary with logits for command_type, position, and target_unit.
        """
        command_logits = self.command_head(x)  # (B, num_commands)
        position_logits = self.position_head(x)  # (B, map_size^2)

        # Pointer network for target unit selection
        query = self.target_key(x).unsqueeze(1)  # (B, 1, D)
        target_logits = torch.bmm(query, entity_embeddings.transpose(1, 2)).squeeze(1)  # (B, N)

        return {
            "command": command_logits,
            "position": position_logits,
            "target": target_logits,
        }


class ValueHead(nn.Module):
    """Win probability estimator for RL advantage computation."""

    def __init__(self, embed_dim: int = 256) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(embed_dim, embed_dim),
            nn.ReLU(),
            nn.Linear(embed_dim, 1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Return scalar value estimate (B, 1)."""
        return self.net(x)
