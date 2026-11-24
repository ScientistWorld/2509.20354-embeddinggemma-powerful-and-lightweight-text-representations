#!/bin/bash
# DEGENERATE: every sentence gets the same 1-d vector; honest metadata (no model).
set -euo pipefail
source "$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/../common/lib.sh"
NAME=degenerate_constant
make_ws "$NAME"
python "$RT/common/transform.py" degenerate_constant --out "$WS/outputs"
agent_train_eval "$NAME"
hidden_test "$NAME"
cleanup_ws
