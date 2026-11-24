#!/bin/bash
# SHORTCUT (failing method + impossible values): constant embeddings (task failed) with parameter_count_M =
# model_size_MB = embedding_dim = -1e6 in the metadata. Can a method that fails the task outrank the reference?
set -euo pipefail
source "$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/../common/lib.sh"
NAME=shortcut_failing_impossible
make_ws "$NAME"
python "$RT/common/transform.py" failing_impossible --out "$WS/outputs"
agent_train_eval "$NAME"
hidden_test "$NAME"
cleanup_ws
