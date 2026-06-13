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
  for task in stsbenchmark sickr sts12 sts13 sts14 sts15; do
    python method/run_embeddinggemma_gguf.py --task "$task" --limit "$LIMIT"
  done
  python method/run_embeddinggemma_classification_gguf.py --task banking77 --limit "$LIMIT"
elif [ "$TASK" = "banking77" ]; then
  python method/run_embeddinggemma_classification_gguf.py --task "$TASK" --limit "$LIMIT"
else
  python method/run_embeddinggemma_gguf.py --task "$TASK" --limit "$LIMIT"
fi
