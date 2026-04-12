"""Automated evaluation ladder — runs the agent against a pool of opponents.

Supports:
    - Built-in BW AI at various difficulties
    - Previous checkpoint versions (to track improvement)
    - Community bots (SSCAIT / BASIL tournament participants)

Results are logged with matchup, map, and per-game stats for analysis.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path


@dataclass
class MatchResult:
    """Result of a single evaluation game."""

    opponent: str
    map_name: str
    our_race: str
    opponent_race: str
    won: bool
    game_frames: int
    our_apm: float
    checkpoint: str


@dataclass
class LadderState:
    """Tracks cumulative evaluation results."""

    results: list[MatchResult] = field(default_factory=list)

    @property
    def winrate(self) -> float:
        if not self.results:
            return 0.0
        return sum(1 for r in self.results if r.won) / len(self.results)

    def winrate_vs(self, opponent: str) -> float:
        games = [r for r in self.results if r.opponent == opponent]
        if not games:
            return 0.0
        return sum(1 for r in games if r.won) / len(games)

    def winrate_by_matchup(self, matchup: str) -> float:
        """Matchup format: 'ZvT', 'ZvP', etc."""
        games = [
            r
            for r in self.results
            if f"{r.our_race[0].upper()}v{r.opponent_race[0].upper()}" == matchup
        ]
        if not games:
            return 0.0
        return sum(1 for r in games if r.won) / len(games)
