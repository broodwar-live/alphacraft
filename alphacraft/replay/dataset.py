"""Replay dataset — converts parsed .rep files into training samples.

Pipeline:
    1. Parse .rep files using replay-parser (via CLI or Python bindings)
    2. Extract per-frame game state + player actions
    3. Encode states into feature tensors (spatial, entity, scalar)
    4. Pair each state with the action taken by the player being learned from
    5. Window into sequences for temporal model input

Each training sample is a (state_sequence, action) pair where:
    - state_sequence: last N frames of encoded game state
    - action: the macro or micro action taken at the current frame
"""

from __future__ import annotations

from pathlib import Path

from torch.utils.data import Dataset


class ReplayDataset(Dataset):  # type: ignore[type-arg]
    """PyTorch dataset over parsed replay training samples."""

    def __init__(
        self,
        replay_dir: Path,
        sequence_length: int = 64,
        player_race: str | None = "zerg",
    ) -> None:
        """Initialize dataset from a directory of .rep files.

        Args:
            replay_dir: Directory containing .rep replay files.
            sequence_length: Number of past frames per training sample.
            player_race: If set, only learn from players of this race.
        """
        self.replay_dir = replay_dir
        self.sequence_length = sequence_length
        self.player_race = player_race
        self.samples: list[dict] = []  # type: ignore[type-arg]

        # TODO: Parse replays and build sample index
        # For each replay:
        #   1. Run replay-parser to get command stream
        #   2. Reconstruct game state at each decision frame
        #   3. Extract (state, action) pairs
        #   4. Append to self.samples

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> dict:  # type: ignore[type-arg]
        # TODO: Load and encode the sample at idx
        raise NotImplementedError("Awaiting replay-parser integration")
