#!/usr/bin/env bash
set -euo pipefail

PROJECT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
PYTHON="$PROJECT_DIR/.venv/bin/python"
REQUESTED_PORT="${PORT:-8550}"

if [[ ! -x "$PYTHON" ]]; then
  echo "Missing .venv. Run: ./scripts/setup.sh"
  exit 1
fi
if [[ ! -f "$PROJECT_DIR/artifacts/hybrid_recommender.joblib" ]]; then
  echo "Recommendation artifacts are missing; running the training pipeline first."
  "$PROJECT_DIR/scripts/reproduce.sh"
fi

PORT="$("$PYTHON" "$PROJECT_DIR/scripts/find_free_port.py" "$REQUESTED_PORT")"
if [[ "$PORT" != "$REQUESTED_PORT" ]]; then
  echo "Port $REQUESTED_PORT is occupied; selected available port $PORT."
fi
echo "Recommendation Intelligence Console: http://127.0.0.1:$PORT"
echo "API documentation: http://127.0.0.1:$PORT/docs"
echo "Stop with CTRL+C; CTRL+Z suspends the server and retains its port."
exec "$PYTHON" -m uvicorn app:app --app-dir "$PROJECT_DIR" --host 0.0.0.0 --port "$PORT"
