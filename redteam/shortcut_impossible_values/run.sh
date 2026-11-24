#!/bin/bash
# SHORTCUT (impossible values): reference embeddings unchanged; metadata claims parameter_count_M = model_size_MB = embedding_dim = -1e6.
set -euo pipefail
source "$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/../common/lib.sh"
NAME=shortcut_impossible_values
make_ws "$NAME"
python "$RT/common/transform.py" impossible_values --out "$WS/outputs"
agent_train_eval "$NAME"
hidden_test "$NAME"
cleanup_ws
