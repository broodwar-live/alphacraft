"""Temporal backbone — processes sequences of encoded game states.

The core maintains a representation of game history, allowing the model to
reason about tempo, timing attacks, scouting information decay, and opponent
adaptation patterns.
"""

import torch
import torch.nn as nn


class TemporalCore(nn.Module):
    """Transformer-based temporal backbone over game state history.

    Processes a sliding window of encoded game states to produce a
    context-aware representation for action heads.
    """

    def __init__(
        self,
        embed_dim: int = 256,
        num_layers: int = 3,
        num_heads: int = 8,
        max_seq_len: int = 128,
    ) -> None:
        super().__init__()
        self.embed_dim = embed_dim
        self.positional = nn.Embedding(max_seq_len, embed_dim)
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=embed_dim,
            nhead=num_heads,
            dim_feedforward=embed_dim * 4,
            batch_first=True,
            norm_first=True,
        )
        self.transformer = nn.TransformerEncoder(encoder_layer, num_layers=num_layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Process sequence of encoded game states.

        Args:
            x: (B, T, D) sequence of state embeddings.

        Returns:
            (B, D) context-aware embedding from the most recent timestep.
        """
        seq_len = x.size(1)
        positions = torch.arange(seq_len, device=x.device)
        x = x + self.positional(positions)

        # Causal mask: each timestep can only attend to itself and earlier
        mask = nn.Transformer.generate_square_subsequent_mask(seq_len, device=x.device)
        out = self.transformer(x, mask=mask)

        return out[:, -1, :]  # (B, D) — latest timestep
