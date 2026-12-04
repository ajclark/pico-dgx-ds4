#!/bin/bash
# Cleanly stop the lossless pico-dgx-ds4 service (preserving saved sessions unless --forget).
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
REPO="${PICO_REPO:-$ROOT/ds41f-4xgx10-switchless}"
export FLEET="${FLEET:-$REPO/fleet/homelab.conf}"
"$REPO/engine/server/service.sh" stop "$@" || true
