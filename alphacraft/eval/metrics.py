"""Evaluation metrics — Elo rating and performance tracking."""

from __future__ import annotations

import math
from dataclasses import dataclass, field


@dataclass
class EloTracker:
    """Tracks Elo ratings for the agent and its opponents.

    Uses standard Elo with K-factor decay as games accumulate.
    """

    ratings: dict[str, float] = field(default_factory=lambda: {"alphacraft": 1200.0})
    games_played: dict[str, int] = field(default_factory=lambda: {"alphacraft": 0})

    def k_factor(self, player: str) -> float:
        """Higher K for fewer games (faster initial convergence)."""
        n = self.games_played.get(player, 0)
        if n < 30:
            return 40.0
        if n < 100:
            return 20.0
        return 10.0

    def expected_score(self, rating_a: float, rating_b: float) -> float:
        return 1.0 / (1.0 + math.pow(10, (rating_b - rating_a) / 400.0))

    def update(self, player_a: str, player_b: str, a_won: bool) -> None:
        """Update ratings after a match."""
        ra = self.ratings.setdefault(player_a, 1200.0)
        rb = self.ratings.setdefault(player_b, 1200.0)

        ea = self.expected_score(ra, rb)
        sa = 1.0 if a_won else 0.0

        ka = self.k_factor(player_a)
        kb = self.k_factor(player_b)

        self.ratings[player_a] = ra + ka * (sa - ea)
        self.ratings[player_b] = rb + kb * ((1.0 - sa) - (1.0 - ea))

        self.games_played[player_a] = self.games_played.get(player_a, 0) + 1
        self.games_played[player_b] = self.games_played.get(player_b, 0) + 1
