#!/bin/bash
# Visible development slice: score methods under outputs/ and write scoring/scores_train.json.
#
# Same contract, metrics and model execution as the hidden test, on the visible data in data/.
# Optional arguments: method directory names to score (default: every method under outputs/).

set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT_DIR"

mkdir -p scoring
python eval/train/evaluate_train.py --outputs-root outputs --output scoring/scores_train.json "$@"
