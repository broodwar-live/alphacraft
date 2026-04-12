"""Reinforcement learning — self-play and bot-pool training.

Phase 2 of the training pipeline. Starting from the imitation-learned checkpoint,
the model improves through self-play and matches against a pool of opponents
(previous versions of itself + community bots).

Uses PPO (Proximal Policy Optimization) with GAE (Generalized Advantage Estimation).

Usage:
    python -m alphacraft.training.rl --checkpoint models/imitation-latest.pt --num-envs 16
"""

from __future__ import annotations

import argparse
import logging
from pathlib import Path

import torch

from alphacraft.model.policy import AlphacraftPolicy

logger = logging.getLogger(__name__)


def compute_gae(
    rewards: torch.Tensor,
    values: torch.Tensor,
    dones: torch.Tensor,
    gamma: float = 0.99,
    lam: float = 0.95,
) -> torch.Tensor:
    """Compute Generalized Advantage Estimation.

    Args:
        rewards: (T,) rewards at each timestep.
        values: (T+1,) value estimates (includes bootstrap value).
        dones: (T,) episode termination flags.
        gamma: Discount factor.
        lam: GAE lambda for bias-variance tradeoff.

    Returns:
        (T,) advantage estimates.
    """
    advantages = torch.zeros_like(rewards)
    last_gae = 0.0

    for t in reversed(range(len(rewards))):
        next_non_terminal = 1.0 - dones[t]
        delta = rewards[t] + gamma * values[t + 1] * next_non_terminal - values[t]
        advantages[t] = last_gae = delta + gamma * lam * next_non_terminal * last_gae

    return advantages


def main() -> None:
    parser = argparse.ArgumentParser(description="RL self-play training")
    parser.add_argument("--checkpoint", type=Path, required=True, help="Imitation checkpoint")
    parser.add_argument("--num-envs", type=int, default=16, help="Parallel game environments")
    parser.add_argument("--total-steps", type=int, default=10_000_000)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--clip-eps", type=float, default=0.2, help="PPO clip epsilon")
    parser.add_argument("--entropy-coef", type=float, default=0.01)
    parser.add_argument("--value-coef", type=float, default=0.5)
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    model = AlphacraftPolicy().to(device)
    if args.checkpoint.exists():
        model.load_state_dict(torch.load(args.checkpoint, map_location=device, weights_only=True))
        logger.info("Loaded checkpoint from %s", args.checkpoint)

    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr)

    # TODO: Initialize parallel OpenBW environments via agent bridge
    # TODO: PPO training loop:
    #   1. Collect rollouts across num_envs environments
    #   2. Compute advantages with GAE
    #   3. PPO update (clipped objective + value loss + entropy bonus)
    #   4. Periodically add current model to opponent pool
    #   5. Log metrics to tensorboard

    logger.info("RL training scaffold ready — awaiting OpenBW environment bridge")


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    main()
