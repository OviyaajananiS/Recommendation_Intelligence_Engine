#!/usr/bin/env bash
set -euo pipefail

PROJECT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
PYTHON="$PROJECT_DIR/.venv/bin/python"

if [[ ! -x "$PYTHON" ]]; then
  echo "Missing .venv. Run: ./scripts/setup.sh"
  exit 1
fi

echo "[1/3] Generating deterministic retail validation data..."
"$PYTHON" "$PROJECT_DIR/scripts/generate_demo_data.py" --output-dir "$PROJECT_DIR/data/demo"
echo "[2/3] Training and evaluating the hybrid ranker..."
"$PYTHON" "$PROJECT_DIR/scripts/train.py" \
  --items "$PROJECT_DIR/data/demo/items.csv" \
  --interactions "$PROJECT_DIR/data/demo/interactions.csv" \
  --output-dir "$PROJECT_DIR/artifacts"
echo "[3/3] Running model, contract, and API tests..."
"$PYTHON" -m pytest "$PROJECT_DIR/tests" -q
echo "Reproduction complete: data, ranking artifacts, API contract, and tests passed."
