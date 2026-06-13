#!/bin/bash
# Run the paper's proposed method.
#
# This script trains/runs the paper's method using code in method/.
#
# Usage:
#   bash scripts/method.sh

set -euo pipefail

cd /home/user

LIMIT="${1:-0}"
python method/run_embeddinggemma_gguf.py --limit "$LIMIT"
