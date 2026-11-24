#!/bin/bash
# Run the paper's method: write outputs/embeddinggemma_gguf/model.json (released EmbeddingGemma
# checkpoint with the model-card task prompts). Extra arguments go to the method script.
#
# Usage:
#   bash scripts/method.sh

set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT_DIR"
export PYTHONPATH="$ROOT_DIR:${PYTHONPATH:-}"

python method/run_embeddinggemma_gguf.py "$@"
