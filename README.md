🇰🇷 [한국어](README.ko.md)

<p align="center">
  <a href="https://github.com/broodwar-live/alphacraft#readme">
    <picture>
      <source media="(prefers-color-scheme: dark)" srcset=".github/assets/banner-dark.png">
      <img alt="alphacraft: learning Brood War from pro replays, early stage" src=".github/assets/banner-light.png" width="100%">
    </picture>
  </a>
</p>

A machine learning agent for StarCraft: Brood War competitive 1v1 play, combining imitation learning from pro replays with reinforcement learning through self-play.

> **Status:** early stage. The model and training code are a first draft, and no agent has been trained yet. See the [roadmap](#roadmap).

## Legal Disclaimer

This project is not affiliated with, endorsed by, or associated with Blizzard Entertainment, Inc. or Microsoft Corporation. "StarCraft" and "Brood War" are registered trademarks of Blizzard Entertainment, Inc. This is a free, open-source, non-commercial community project built by fans for fans.

## Overview

alphacraft learns to play Brood War at a competitive level through two phases:

1. **Imitation learning** — supervised training on professional replay data to learn macro strategy, build orders, and army positioning
2. **Reinforcement learning** — self-play and play against bot pools to refine tactics and discover novel strategies beyond human play

The agent interfaces with the game through [BWAPI](https://github.com/bwapi/bwapi) via [OpenBW](https://github.com/OpenBW/openbw), enabling headless training at scale on Linux without the original game client.

## Architecture

```
┌─────────────────────────────────────────────────┐
│                  Training Loop                   │
│  (Python: PyTorch, imitation + RL)               │
└──────────────────┬──────────────────────────────┘
                   │ shared memory / gRPC
┌──────────────────▼──────────────────────────────┐
│                  Agent Bridge                     │
│  (C++: BWAPI client, state encoding, actions)    │
└──────────────────┬──────────────────────────────┘
                   │ BWAPI
┌──────────────────▼──────────────────────────────┐
│                  OpenBW Engine                    │
│  (headless BW simulation)                        │
└─────────────────────────────────────────────────┘
```

### Model

- **Spatial encoder** — CNN over map/minimap features (terrain, units, fog of war)
- **Entity encoder** — per-unit features (type, health, position, orders)
- **Temporal core** — transformer layers over recent game states
- **Action heads** — hierarchical: macro decisions (build order, expansion timing, army composition) at low frequency, micro commands (unit control) at high frequency
- **Value head** — predicted win probability for RL training

### Replay Pipeline

Pro replay files (`.rep`) are parsed using [bw-engine](https://github.com/broodwar-live/bw-engine) to extract training features: build orders, army compositions, APM patterns, and command sequences with full game state reconstruction.

## Project Structure

```
alphacraft/
├── agent/                  # C++ BWAPI bot client
│   ├── src/
│   │   ├── bot.cpp         # BWAPI event handlers
│   │   ├── bridge.cpp      # Shared memory bridge to Python
│   │   ├── features.cpp    # Game state → tensor encoding
│   │   └── actions.cpp     # Model output → BWAPI commands
│   ├── include/
│   └── CMakeLists.txt
├── alphacraft/             # Python ML package
│   ├── model/              # Neural network architecture
│   ├── training/           # Imitation + RL training loops
│   ├── replay/             # Replay → training data pipeline
│   └── eval/               # Evaluation and metrics
├── infra/
│   ├── docker/             # OpenBW + training environment
│   └── scripts/            # Launch scripts
└── tests/
```

## Development

### Prerequisites

- Python 3.12+, PyTorch 2.x
- C++20 compiler, CMake 3.20+
- OpenBW and BWAPI headers
- Docker (for reproducible training environment)

### Setup

```bash
# Python environment
python -m venv .venv
source .venv/bin/activate
pip install -e ".[dev]"

# C++ agent
cd agent && mkdir build && cd build
cmake .. && make
```

### Training

```bash
# Phase 1: Imitation learning from pro replays
python -m alphacraft.training.imitation --replays data/replays/ --epochs 50

# Phase 2: Reinforcement learning via self-play
python -m alphacraft.training.rl --checkpoint models/imitation-latest.pt --num-envs 16
```

## Roadmap

- [ ] Replay feature extraction pipeline
- [ ] Imitation learning on pro Zerg builds
- [ ] BWAPI agent bridge with OpenBW
- [ ] Macro-only bot that executes learned build orders vs built-in AI
- [ ] Micro model for army control
- [ ] RL self-play training loop
- [ ] Evaluation ladder against community bots
- [ ] Multi-race support

## Related Projects

- [broodwar-live/bw-engine](https://github.com/broodwar-live/bw-engine) — Rust replay parser used for training data extraction
- [broodwar-live/broodwar.live](https://github.com/broodwar-live/broodwar.live) — broodwar.live web platform

## License

MIT
