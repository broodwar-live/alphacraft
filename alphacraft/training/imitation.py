"""Imitation learning — supervised training from professional replay data.

Phase 1 of the training pipeline. The model learns to predict pro player actions
given the game state, bootstrapping macro strategy and basic micro patterns
before RL self-play refinement.

Training data comes from parsed .rep files via the replay-parser crate, processed
into (state, action) pairs by the alphacraft.replay module.

Usage:
    python -m alphacraft.training.imitation --replays data/replays/ --epochs 50
"""

from __future__ import annotations

import argparse
import logging
from pathlib import Path

import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from alphacraft.model.policy import AlphacraftPolicy

logger = logging.getLogger(__name__)


def train_epoch(
    model: AlphacraftPolicy,
    loader: DataLoader,  # type: ignore[type-arg]
    optimizer: torch.optim.Optimizer,
    device: torch.device,
) -> float:
    """Run one epoch of imitation learning.

    Loss = cross-entropy on macro actions + cross-entropy on micro commands
    + MSE on position prediction (discretized).
    """
    model.train()
    total_loss = 0.0

    for batch in loader:
        # TODO: Unpack batch from replay dataset
        # state_seq, entities, entity_mask, macro_targets, micro_targets = batch
        optimizer.zero_grad()

        # TODO: Forward pass and loss computation
        # outputs = model(state_seq.to(device), entities.to(device))
        # loss = compute_imitation_loss(outputs, targets)
        # loss.backward()

        optimizer.step()

    return total_loss / max(len(loader), 1)


def main() -> None:
    parser = argparse.ArgumentParser(description="Imitation learning from pro replays")
    parser.add_argument("--replays", type=Path, required=True, help="Path to replay directory")
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--checkpoint-dir", type=Path, default=Path("models"))
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    logger.info("Training on %s", device)

    model = AlphacraftPolicy().to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr)

    # TODO: Build dataset from parsed replays
    # dataset = ReplayDataset(args.replays)
    # loader = DataLoader(dataset, batch_size=args.batch_size, shuffle=True)

    logger.info(
        "Model parameters: %s",
        f"{sum(p.numel() for p in model.parameters()):,}",
    )

    # TODO: Training loop once dataset is ready
    logger.info("Imitation training scaffold ready — awaiting replay dataset implementation")


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    main()
