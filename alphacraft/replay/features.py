"""Feature extraction from parsed replay data.

Converts the raw command stream and derived game state from replay-parser
into the tensor format expected by the model.

This module bridges the gap between the Rust replay-parser output (JSON or
binary) and PyTorch tensors.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch

# Map grid resolution for spatial features (downsampled from actual map tiles)
SPATIAL_GRID_SIZE = 64

# Maximum entities tracked per frame
MAX_ENTITIES = 200


@dataclass
class GameState:
    """Decoded game state at a single frame."""

    frame: int
    minerals: int
    gas: int
    supply_used: int
    supply_total: int
    units: list[dict]  # type: ignore[type-arg]
    buildings: list[dict]  # type: ignore[type-arg]
    visible_enemy_units: list[dict]  # type: ignore[type-arg]
    upgrades: list[str]
    researches: list[str]


def encode_spatial(state: GameState, map_width: int, map_height: int) -> torch.Tensor:
    """Encode spatial features as a (C, H, W) tensor.

    Feature planes include:
        - Own unit density by type category (worker, army, building)
        - Enemy unit density (visible only)
        - Resource locations and amounts
    """
    channels = 6  # own_workers, own_army, own_buildings, enemy_units, minerals, gas
    grid = np.zeros((channels, SPATIAL_GRID_SIZE, SPATIAL_GRID_SIZE), dtype=np.float32)

    # TODO: Project unit positions onto grid, normalize
    # Scale factor: map_width/SPATIAL_GRID_SIZE, map_height/SPATIAL_GRID_SIZE

    return torch.from_numpy(grid)


def encode_entities(state: GameState) -> tuple[torch.Tensor, torch.Tensor]:
    """Encode per-unit features as (N, F) tensor with padding mask.

    Per-entity features:
        - Unit type (one-hot or embedded ID)
        - Normalized position (x, y)
        - Health / max_health
        - Shields / max_shields (Protoss)
        - Energy / max_energy (casters)
        - Current order ID
        - Is enemy flag
    """
    feature_dim = 64
    entities = np.zeros((MAX_ENTITIES, feature_dim), dtype=np.float32)
    mask = np.ones(MAX_ENTITIES, dtype=bool)  # True = padding

    all_units = state.units + state.visible_enemy_units
    for i, unit in enumerate(all_units[:MAX_ENTITIES]):
        # TODO: Encode each unit's features
        mask[i] = False

    return torch.from_numpy(entities), torch.from_numpy(mask)


def encode_scalars(state: GameState) -> torch.Tensor:
    """Encode global scalar features as a (F,) tensor.

    Includes: minerals, gas, supply used/total, frame number,
    upgrade/research completion flags.
    """
    scalars = np.array(
        [
            state.minerals / 10000.0,
            state.gas / 10000.0,
            state.supply_used / 200.0,
            state.supply_total / 200.0,
            state.frame / 100000.0,
        ],
        dtype=np.float32,
    )

    # Pad to expected scalar feature dimension
    padded = np.zeros(16, dtype=np.float32)
    padded[: len(scalars)] = scalars

    return torch.from_numpy(padded)
