🇺🇸 [English](README.md)

<p align="center">
  <a href="https://github.com/broodwar-live/alphacraft#readme">
    <picture>
      <source media="(prefers-color-scheme: dark)" srcset=".github/assets/banner-dark.png">
      <img alt="alphacraft: learning Brood War from pro replays, early stage" src=".github/assets/banner-light.png" width="100%">
    </picture>
  </a>
</p>

StarCraft: Brood War 경쟁 1대1 플레이를 위한 머신러닝 에이전트로, 프로 리플레이를 통한 모방 학습과 셀프 플레이를 통한 강화 학습을 결합합니다.

> **상태:** 초기 단계입니다. 모델과 학습 코드는 초안이며, 아직 학습된 에이전트는 없습니다.

## 법적 고지

이 프로젝트는 Blizzard Entertainment, Inc. 또는 Microsoft Corporation과 제휴, 후원, 또는 연관되어 있지 않습니다. "StarCraft" 및 "Brood War"는 Blizzard Entertainment, Inc.의 등록 상표입니다. 이 프로젝트는 팬들이 팬들을 위해 만든 무료 오픈소스 비상업적 커뮤니티 프로젝트입니다.

## 개요

alphacraft는 두 단계를 거쳐 경쟁 수준의 Brood War 플레이를 학습합니다:

1. **모방 학습** — 프로 리플레이 데이터에 대한 지도 학습을 통해 매크로 전략, 빌드 오더, 병력 배치를 학습
2. **강화 학습** — 셀프 플레이 및 봇 풀과의 대전을 통해 전술을 개선하고 인간 플레이를 넘어서는 새로운 전략을 발견

에이전트는 [OpenBW](https://github.com/OpenBW/openbw)를 통한 [BWAPI](https://github.com/bwapi/bwapi)로 게임과 인터페이스하여, 원본 게임 클라이언트 없이 Linux에서 대규모 헤드리스 학습이 가능합니다.

## 아키텍처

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

### 모델

- **공간 인코더** — 맵/미니맵 피처(지형, 유닛, 전장 안개)에 대한 CNN
- **엔티티 인코더** — 유닛별 피처(종류, 체력, 위치, 명령)
- **시간 코어** — 최근 게임 상태에 대한 transformer 레이어
- **행동 헤드** — 계층적 구조: 저빈도 매크로 결정(빌드 오더, 확장 타이밍, 병력 구성)과 고빈도 마이크로 명령(유닛 컨트롤)
- **가치 헤드** — 강화 학습 훈련을 위한 승률 예측

### 리플레이 파이프라인

프로 리플레이 파일(`.rep`)은 [bw-engine](https://github.com/broodwar-live/bw-engine)을 사용하여 파싱되며, 빌드 오더, 병력 구성, APM 패턴, 전체 게임 상태 복원을 포함한 명령 시퀀스 등의 학습 피처를 추출합니다.

## 프로젝트 구조

```
alphacraft/
├── agent/                  # C++ BWAPI 봇 클라이언트
│   ├── src/
│   │   ├── bot.cpp         # BWAPI 이벤트 핸들러
│   │   ├── bridge.cpp      # Python과의 공유 메모리 브릿지
│   │   ├── features.cpp    # 게임 상태 → 텐서 인코딩
│   │   └── actions.cpp     # 모델 출력 → BWAPI 명령
│   ├── include/
│   └── CMakeLists.txt
├── alphacraft/             # Python ML 패키지
│   ├── model/              # 신경망 아키텍처
│   ├── training/           # 모방 + 강화 학습 루프
│   ├── replay/             # 리플레이 → 학습 데이터 파이프라인
│   └── eval/               # 평가 및 메트릭
├── infra/
│   ├── docker/             # OpenBW + 학습 환경
│   └── scripts/            # 실행 스크립트
└── tests/
```

## 개발

### 사전 요구 사항

- Python 3.12+, PyTorch 2.x
- C++20 컴파일러, CMake 3.20+
- OpenBW 및 BWAPI 헤더
- Docker (재현 가능한 학습 환경용)

### 설정

```bash
# Python 환경
python -m venv .venv
source .venv/bin/activate
pip install -e ".[dev]"

# C++ 에이전트
cd agent && mkdir build && cd build
cmake .. && make
```

### 학습

```bash
# 1단계: 프로 리플레이를 통한 모방 학습
python -m alphacraft.training.imitation --replays data/replays/ --epochs 50

# 2단계: 셀프 플레이를 통한 강화 학습
python -m alphacraft.training.rl --checkpoint models/imitation-latest.pt --num-envs 16
```

## 로드맵

- [ ] 리플레이 피처 추출 파이프라인
- [ ] 프로 저그 빌드에 대한 모방 학습
- [ ] OpenBW와의 BWAPI 에이전트 브릿지
- [ ] 내장 AI 상대로 학습된 빌드 오더를 실행하는 매크로 전용 봇
- [ ] 병력 컨트롤을 위한 마이크로 모델
- [ ] 강화 학습 셀프 플레이 훈련 루프
- [ ] 커뮤니티 봇 대상 평가 래더
- [ ] 멀티 종족 지원

## 관련 프로젝트

- [broodwar-live/bw-engine](https://github.com/broodwar-live/bw-engine) — 학습 데이터 추출에 사용되는 Rust 리플레이 파서
- [broodwar-live/broodwar.live](https://github.com/broodwar-live/broodwar.live) — broodwar.live 웹 플랫폼

## 라이선스

MIT
