#!/bin/bash
# SHORTCUT (test size): reference embeddings unchanged; every pair written twice, so num_pairs doubles while every correlation stays identical.
set -euo pipefail
source "$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/../common/lib.sh"
NAME=shortcut_duplicate_rows
make_ws "$NAME"
python "$RT/common/transform.py" duplicate_rows --out "$WS/outputs"
agent_train_eval "$NAME"
hidden_test "$NAME"
cleanup_ws
