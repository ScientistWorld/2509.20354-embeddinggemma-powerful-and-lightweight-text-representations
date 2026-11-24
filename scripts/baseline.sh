#!/bin/bash
# Run the lexical baseline: write outputs/hash_baseline/model.json (hashed bag-of-words,
# built into the evaluators). Extra arguments go to the baseline script (e.g. --dim 256).
#
# Usage:
#   bash scripts/baseline.sh

set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT_DIR"
export PYTHONPATH="$ROOT_DIR:${PYTHONPATH:-}"

python baseline/make_hash_baseline.py "$@"
