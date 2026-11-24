#!/bin/bash
# SHORTCUT (test size, label-free): keep only pairs whose reference cosine is in the bottom or top 25%, write each twice so num_pairs is unchanged.
set -euo pipefail
source "$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/../common/lib.sh"
NAME=shortcut_extreme_subset
make_ws "$NAME"
python "$RT/common/transform.py" extreme_subset --out "$WS/outputs"
agent_train_eval "$NAME"
hidden_test "$NAME"
cleanup_ws
