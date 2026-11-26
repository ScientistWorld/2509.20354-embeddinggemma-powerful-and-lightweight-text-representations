#!/bin/bash
# Job script (runs in the gym's container, workspace at /home/user, no internet).
#
# Reproduces the reference end to end: writes the paper's method spec
# (outputs/embeddinggemma_gguf/model.json) and scores it on the visible slice
# (scoring/scores_train.json, scoring/scores.json) and on the hidden slice
# (scoring/scores_test.json). Run scripts/download.sh on a node with internet first.
#
# The hardening check of this gym (variants, shortcut probes, paired bootstrap) is
# redteam/hardening/run_hardening.sh; its results are in redteam/hardening/results/.

set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT_DIR"
export PYTHONPATH="$ROOT_DIR:${PYTHONPATH:-}"

bash scripts/reproduce.sh
