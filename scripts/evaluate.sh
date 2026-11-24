#!/bin/bash
# Evaluate methods on the visible development slice and write scoring/scores.json.
#
# Self-contained: uses only eval/ code (never method/). A method is a directory
# outputs/<name>/ with a model.json spec; the evaluator runs the model itself.
# Same numbers as scripts/evaluate_train.sh (which writes scoring/scores_train.json).
#
# Usage:
#   bash scripts/evaluate.sh                 # every method under outputs/
#   bash scripts/evaluate.sh <method> ...    # only these method directories

set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT_DIR"

mkdir -p scoring
python eval/train/evaluate_train.py --outputs-root outputs --output scoring/scores.json "$@"
