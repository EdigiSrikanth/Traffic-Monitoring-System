#!/usr/bin/env bash
# Start the data services (if needed) and the API + dashboard on http://<host>:${PORT:-8610}
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")"
docker compose up -d timescaledb redis >/dev/null
for i in $(seq 1 30); do
  docker compose ps timescaledb --format '{{.Health}}' | grep -q healthy && break; sleep 1
done
[ -f web/dist/index.html ] || echo "note: dashboard not built yet (cd web && npm install && npm run build)"
exec ./run.sh -m uvicorn api.main:app --host "${HOST:-0.0.0.0}" --port "${PORT:-8610}" --log-level info
