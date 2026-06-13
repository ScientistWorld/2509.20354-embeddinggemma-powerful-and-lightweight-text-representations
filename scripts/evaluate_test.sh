#!/bin/bash
# Evaluate the held-out test slice for every method scored on the train slice.
# Arguments, when supplied, are explicit artifact paths matching evaluate.sh.

set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT_DIR"
export PYTHONPATH="$ROOT_DIR:${PYTHONPATH:-}"

mkdir -p scoring

if [ "$#" -gt 0 ]; then
  python eval/test/evaluate_embeddings_split.py --inputs "$@" --methods-from scoring/scores_train.json --output scoring/scores_test.json
else
  python eval/test/evaluate_embeddings_split.py \
    --discover-root outputs \
    --methods-from scoring/scores_train.json \
    --output scoring/scores_test.json
fi
