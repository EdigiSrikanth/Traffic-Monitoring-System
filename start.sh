#!/usr/bin/env bash
# Start the data services (if needed) and the API + dashboard on http://<host>:${PORT:-8610}
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")"
docker compose up -d timescaledb redis >/dev/null
for i in $(seq 1 30); do
  docker compose ps timescaledb --format '{{.Health}}' | grep -q healthy && break; sleep 1
done
[ -f web/dist/index.html ] || echo "note: dashboard not built yet (cd web && npm install && npm run build)"
# An empty API_KEY turns auth off; refuse that on all interfaces unless explicitly allowed.
KEY="${API_KEY:-$(grep -E '^API_KEY=' .env 2>/dev/null | tail -1 | cut -d= -f2-)}"
if [ -z "$KEY" ] && [ "${HOST:-0.0.0.0}" != "127.0.0.1" ] && [ "${ALLOW_NO_AUTH:-0}" != "1" ]; then
  echo "refusing to start: API_KEY is empty and HOST=${HOST:-0.0.0.0} is reachable from the network." >&2
  echo "set API_KEY in .env, or HOST=127.0.0.1, or ALLOW_NO_AUTH=1 on a trusted network." >&2
  exit 1
fi
# Push ingest (drones / encoders publish to us): our own MediaMTX on 11935/18554/18890/18889.
# It keeps running across API restarts so publishers are not dropped. MEDIAMTX_ENABLED=0 skips it.
if [ "${MEDIAMTX_ENABLED:-1}" = "1" ]; then
  PORT="${PORT:-8610}" ./run.sh -m services.mediamtx start || echo "warning: push ingest (MediaMTX) not started; pull cameras still work" >&2
fi
exec ./run.sh -m uvicorn api.main:app --host "${HOST:-0.0.0.0}" --port "${PORT:-8610}" --log-level info
