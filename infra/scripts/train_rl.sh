#!/usr/bin/env bash
# Launch RL self-play training from an imitation checkpoint.
set -euo pipefail

CHECKPOINT="${1:?Usage: $0 <checkpoint_path> [num_envs]}"
NUM_ENVS="${2:-16}"

python -m alphacraft.training.rl \
    --checkpoint "$CHECKPOINT" \
    --num-envs "$NUM_ENVS"
