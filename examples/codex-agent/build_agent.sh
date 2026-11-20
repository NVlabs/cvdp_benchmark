#!/bin/bash

# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

set -euo pipefail

BUILD_COMMERCIAL="${BUILD_COMMERCIAL:-0}"
CODEX_VERSION="${CODEX_VERSION:-0.155.0}"
SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"

usage() {
    echo "Usage: $0 [--commercial]"
    echo ""
    echo "Builds codex-agent by default. Pass --commercial or set"
    echo "BUILD_COMMERCIAL=1 to also build codex-agent-commercial."
    echo "The commercial image reuses the existing verification image selected"
    echo "by VERIF_EDA_IMAGE (environment > repository .env > runner default)."
    echo "Set CODEX_VERSION to pin the CLI package (default: 0.155.0)."
}

while [ $# -gt 0 ]; do
    case "$1" in
        --commercial)
            BUILD_COMMERCIAL=1
            shift
            ;;
        -h|--help)
            usage
            exit 0
            ;;
        *)
            echo "ERROR: unknown argument: $1" >&2
            usage >&2
            exit 1
            ;;
    esac
done

if [ "$BUILD_COMMERCIAL" = "1" ]; then
    # Use the runner's configuration parser; .env is data, never shell code.
    VERIF_EDA_IMAGE="$(
        cd -- "$SCRIPT_DIR/../.."
        python3 -c 'import logging; logging.disable(logging.CRITICAL); from src.config_manager import config; print(config.get("VERIF_EDA_IMAGE"))'
    )"
fi

echo "Building codex-agent with Codex ${CODEX_VERSION}..."
docker build \
    --build-arg "CODEX_VERSION=${CODEX_VERSION}" \
    -f "$SCRIPT_DIR/Dockerfile" \
    -t codex-agent "$SCRIPT_DIR"

if [ "$BUILD_COMMERCIAL" = "1" ]; then
    echo "Building codex-agent-commercial with Codex ${CODEX_VERSION}..."
    docker build \
        --build-arg "CODEX_VERSION=${CODEX_VERSION}" \
        --build-arg "VERIF_EDA_IMAGE=${VERIF_EDA_IMAGE}" \
        -f "$SCRIPT_DIR/Dockerfile.commercial" \
        -t codex-agent-commercial "$SCRIPT_DIR"
fi

echo "Build complete. See $SCRIPT_DIR/README.md for authentication and run commands."
