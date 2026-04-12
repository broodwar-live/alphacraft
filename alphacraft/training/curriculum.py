"""Curriculum learning — progressive difficulty scheduling.

Controls the training progression:
    1. Start with macro-only play against built-in AI (easiest difficulty)
    2. Increase built-in AI difficulty as macro winrate climbs
    3. Introduce micro control objectives
    4. Transition to self-play
    5. Add past model snapshots and community bots to opponent pool
    6. Gradually increase opponent strength distribution

Also manages race-specific curriculum — initial training focuses on one race
(Zerg) before expanding to others.
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass
class CurriculumStage:
    """A training curriculum stage definition."""

    name: str
    opponent: str  # "builtin-easy", "builtin-hard", "self", "pool"
    macro_only: bool
    min_winrate_to_advance: float
    min_games_at_stage: int


# Default curriculum progression
DEFAULT_STAGES = [
    CurriculumStage(
        name="macro-vs-easy",
        opponent="builtin-easy",
        macro_only=True,
        min_winrate_to_advance=0.90,
        min_games_at_stage=500,
    ),
    CurriculumStage(
        name="macro-vs-hard",
        opponent="builtin-hard",
        macro_only=True,
        min_winrate_to_advance=0.80,
        min_games_at_stage=1000,
    ),
    CurriculumStage(
        name="full-vs-hard",
        opponent="builtin-hard",
        macro_only=False,
        min_winrate_to_advance=0.85,
        min_games_at_stage=1000,
    ),
    CurriculumStage(
        name="self-play",
        opponent="self",
        macro_only=False,
        min_winrate_to_advance=0.60,  # Against historical snapshots
        min_games_at_stage=5000,
    ),
    CurriculumStage(
        name="bot-pool",
        opponent="pool",
        macro_only=False,
        min_winrate_to_advance=1.0,  # Terminal stage — never advances
        min_games_at_stage=0,
    ),
]
