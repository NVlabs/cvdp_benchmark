# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

FROM nvidia/cvdp-sim:v1.0.0

ARG DEBIAN_FRONTEND=noninteractive
ARG CODEX_VERSION=0.155.0

# Install Node.js 22 and its bundled npm for the Codex CLI launcher.
RUN curl -fsSL https://deb.nodesource.com/setup_22.x | bash - && \
    apt-get install -y --no-install-recommends nodejs && \
    rm -rf /var/lib/apt/lists/*

RUN npm install -g "@openai/codex@${CODEX_VERSION}" && \
    codex --version

# Verify the inherited OSS verification toolchain.
RUN command -v iverilog && \
    command -v verilator && \
    command -v yosys && \
    python3 -m pytest --version

RUN useradd -m -u 1001 -s /bin/bash codex && \
    install -d -m 1777 /opt/cvdp-runtime && \
    mkdir -p /code && chown codex:codex /code

ENV HOME=/home/codex
WORKDIR /app
COPY agent.py .
RUN chmod 755 agent.py

# The benchmark may override this user with its host UID. The wrapper creates
# a temporary writable HOME for either case.
USER codex
WORKDIR /code
ENTRYPOINT ["python3", "/app/agent.py"]
