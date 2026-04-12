# bw-cerebrate

A machine learning agent for StarCraft: Brood War competitive 1v1 play.

## Legal Disclaimer

This project is not affiliated with, endorsed by, or associated with Blizzard Entertainment, Inc. or Microsoft Corporation. "StarCraft" and "Brood War" are registered trademarks of Blizzard Entertainment, Inc. This is a free, open-source, non-commercial community project built by fans for fans.

## Architecture

- **Python** (PyTorch) for model definition, training, and evaluation
- **C++** (BWAPI + OpenBW) for game interaction and real-time inference
- **Rust** (via replay-parser) for training data extraction from .rep files

Two-phase training: imitation learning from pro replays, then RL self-play.

## Conventions

### Python
- Python 3.12+, PyTorch 2.x
- Formatting: `ruff format`, linting: `ruff check`
- Type checking: `mypy --strict`
- Tests: `pytest` in `tests/`

### C++
- C++20, CMake 3.20+
- BWAPI for game interface, OpenBW for headless training

### Git
- Follow conventions in the parent `.claude` repo: `rules/git.md`
- Conventional commits: `feat:`, `fix:`, `docs:`, `refactor:`, `test:`, `chore:`

## Key Dependencies

- [replay-parser](https://github.com/broodwar-live/replay-parser) — Rust crate for .rep parsing, provides training data
- [OpenBW](https://github.com/OpenBW/openbw) — headless BW engine for training at scale
- [BWAPI](https://github.com/bwapi/bwapi) — standard bot API for StarCraft: Brood War
