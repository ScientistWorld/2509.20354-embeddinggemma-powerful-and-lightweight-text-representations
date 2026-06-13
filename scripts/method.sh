#!/bin/bash
# Run the paper's proposed method.
#
# This script trains/runs the paper's method using code in method/.
#
# Usage:
#   bash scripts/method.sh

set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT_DIR"
export PYTHONPATH="$ROOT_DIR:${PYTHONPATH:-}"

LIMIT="${1:-0}"
TASK="${2:-all}"

if [ "$TASK" = "all" ]; then
  python method/run_embeddinggemma_gguf.py --task stsbenchmark --limit "$LIMIT"
  python method/run_embeddinggemma_gguf.py --task sickr --limit "$LIMIT"
else
  python method/run_embeddinggemma_gguf.py --task "$TASK" --limit "$LIMIT"
fi
