#!/usr/bin/env bash
# Launch imitation learning training.
set -euo pipefail

REPLAY_DIR="${1:?Usage: $0 <replay_dir> [epochs]}"
EPOCHS="${2:-50}"
CHECKPOINT_DIR="models/imitation"

mkdir -p "$CHECKPOINT_DIR"

python -m alphacraft.training.imitation \
    --replays "$REPLAY_DIR" \
    --epochs "$EPOCHS" \
    --checkpoint-dir "$CHECKPOINT_DIR"
