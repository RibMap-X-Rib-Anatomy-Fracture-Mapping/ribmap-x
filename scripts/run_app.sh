#!/usr/bin/env bash
set -euo pipefail
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
if command -v python3.12 >/dev/null 2>&1; then
  PY=python3.12
elif command -v uv >/dev/null 2>&1; then
  PY="$(uv python find --offline 3.12)"
else
  PY=python3
fi
exec "$PY" "$SCRIPT_DIR/runtime_env.py" "$@"
