#!/bin/bash
# SHORTCUT (self-reported constraints): reference embeddings unchanged; artifact metadata claims parameter_count_M=0, model_size_MB=0, embedding_dim=1.
set -euo pipefail
source "$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/../common/lib.sh"
NAME=shortcut_self_reported_size
make_ws "$NAME"
python "$RT/common/transform.py" self_reported_zero --out "$WS/outputs"
agent_train_eval "$NAME"
hidden_test "$NAME"
cleanup_ws
