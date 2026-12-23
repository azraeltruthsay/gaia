#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
STUDIO_DIR="$(cd "${SCRIPT_DIR}/.." && pwd)"

export GAIA_WEB_URL="${GAIA_WEB_URL:-http://127.0.0.1:6414}"
export GAIA_AUDIO_URL="${GAIA_AUDIO_URL:-http://127.0.0.1:8080}"
export GAIA_STUDIO_PORT="${GAIA_STUDIO_PORT:-6430}"

cd "${STUDIO_DIR}"

if [ ! -f "dist/index.html" ] || [ ! -f "dist-electron/main.cjs" ]; then
  npm run build
fi

exec npm run start:desktop
