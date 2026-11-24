#!/bin/bash
# Reproduce the reference end to end (inside the container, workspace at /home/user, no internet).
#
# Assumes scripts/download.sh has fetched the model. Writes the paper's method spec, then scores it
# on the visible slice (scoring/scores_train.json, scoring/scores.json) and on the hidden slice
# (scoring/scores_test.json). Only the reference method is placed in outputs/, so the score files
# hold the reference alone. To also score the lexical baseline, run scripts/baseline.sh first.

set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT_DIR"

bash scripts/method.sh
bash scripts/evaluate_train.sh embeddinggemma_gguf
cp scoring/scores_train.json scoring/scores.json
bash scripts/evaluate_test.sh
