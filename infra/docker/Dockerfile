# Training environment: OpenBW + Python ML stack
#
# OpenBW provides a headless, Linux-native BW engine that implements the BWAPI
# interface. This allows running thousands of parallel games for self-play
# training without Wine or the original game client.

FROM ubuntu:24.04 AS base

RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential \
    cmake \
    git \
    python3 \
    python3-pip \
    python3-venv \
    && rm -rf /var/lib/apt/lists/*

# Build OpenBW from source
# TODO: Pin to a specific commit/tag for reproducibility
# RUN git clone https://github.com/OpenBW/openbw.git /opt/openbw \
#     && cd /opt/openbw && mkdir build && cd build \
#     && cmake .. && make -j$(nproc) && make install

# Python ML dependencies
WORKDIR /app
COPY pyproject.toml .
RUN python3 -m venv /app/.venv \
    && /app/.venv/bin/pip install --no-cache-dir -e ".[dev]"

COPY . .

ENV PATH="/app/.venv/bin:$PATH"

CMD ["bash"]
