#!/bin/bash
# Evaluate the visible train slice of pre-generated STS embedding artifacts.
# Arguments, when supplied, are explicit artifact paths matching evaluate.sh.

set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT_DIR"
export PYTHONPATH="$ROOT_DIR:${PYTHONPATH:-}"

mkdir -p scoring

if [ "$#" -gt 0 ]; then
  python eval/train/evaluate_embeddings_split.py --inputs "$@" --output scoring/scores_train.json
else
  python eval/train/evaluate_embeddings_split.py --discover-root outputs --output scoring/scores_train.json
fi
