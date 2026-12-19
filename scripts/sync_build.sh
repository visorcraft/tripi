#!/usr/bin/env bash
# Maintainer utility: incremental rsync + remote build on a CIX P1 (Sky1) board.
# Usage:
#   TRIPI_REMOTE_HOST=my-op6p ./scripts/sync_build.sh [--no-build]
#   TRIPI_REMOTE_HOST=user@192.168.1.50 TRIPI_REMOTE_DIR=~/projects/tripi ./scripts/sync_build.sh
set -euo pipefail

REMOTE_HOST="${TRIPI_REMOTE_HOST:-}"
REMOTE_DIR="${TRIPI_REMOTE_DIR:-~/projects/tripi}"

if [[ -z "$REMOTE_HOST" ]]; then
  echo "Usage: TRIPI_REMOTE_HOST=<ssh-host> [TRIPI_REMOTE_DIR=~/projects/tripi] $0 [--no-build]" >&2
  exit 2
fi

REPO="$(cd "$(dirname "$0")/.." && pwd)"
rsync -az --delete \
  --exclude '.git' --exclude 'build' --exclude 'build-san' --exclude 'vendor' \
  "$REPO/" "${REMOTE_HOST}:${REMOTE_DIR}/"

if [[ "${1:-}" != "--no-build" ]]; then
  ssh "$REMOTE_HOST" "cd ${REMOTE_DIR} && make -j8"
fi
