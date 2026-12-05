#!/usr/bin/env bash
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$ROOT"

if [ ! -d ".venv" ]; then
  python3 -m venv .venv
  .venv/bin/pip install -r requirements.txt
fi

if [ ! -f "frontend/dist/index.html" ]; then
  (cd frontend && npm install && npm run build)
fi

echo "Starting CausalTwin on http://127.0.0.1:8000 ..."
exec .venv/bin/uvicorn backend.main:app --host 127.0.0.1 --port 8000
