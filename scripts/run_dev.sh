#!/usr/bin/env bash
# scripts/run_dev.sh
# -------------------
# Start the Flask development server.
#
# Usage:
#   chmod +x scripts/run_dev.sh
#   ./scripts/run_dev.sh

set -euo pipefail

PROJECT_ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$PROJECT_ROOT"

export PYTHONPATH="$PROJECT_ROOT"
export FLASK_DEBUG=1
export LOG_LEVEL=DEBUG

echo "═══════════════════════════════════════"
echo "  TERRA — Offroad Terrain Segmentation"
echo "  Development Server"
echo "═══════════════════════════════════════"
echo "  Model path : ${MODEL_PATH:-models/weights/offroad_best_model_fast.pth}"
echo "  Device     : ${DEVICE:-auto}"
echo "  URL        : http://localhost:${PORT:-5000}"
echo "═══════════════════════════════════════"
echo ""

python -m backend.app
