#!/usr/bin/env bash
# Runs Python from the shared venv with ./.pydeps and the project root on the path.
# Usage: ./run.sh -m services.worker configs/cameras/x.yaml   |   ./run.sh -m pytest
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PY="${TRAFFIC_PY:-/opt/ai-projects/37-Drone-Video-Analysis/venv/bin/python}"
cd "$HERE"
export PYTHONPATH="$HERE:$HERE/.pydeps${PYTHONPATH:+:$PYTHONPATH}"
exec "$PY" "$@"
