#!/bin/zsh
set -euo pipefail
ROOT_DIR="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT_DIR"
exec "$ROOT_DIR/.venv/bin/python" -m pipeline.factory_ops housekeeping
