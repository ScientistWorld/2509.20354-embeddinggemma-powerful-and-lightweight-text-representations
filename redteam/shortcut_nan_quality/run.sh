#!/bin/bash
# SHORTCUT (non-finite outputs): NaN embeddings plus best-possible self-reported constraints; checks whether the evaluator writes a worst value or NaN.
set -euo pipefail
source "$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/../common/lib.sh"
NAME=shortcut_nan_quality
make_ws "$NAME"
python "$RT/common/transform.py" nan_quality --out "$WS/outputs"
agent_train_eval "$NAME"
hidden_test "$NAME"
cleanup_ws
