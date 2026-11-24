#!/bin/bash
# WEAKER (key idea removed): same Q8 checkpoint, last-token pooling instead of the paper's mean pooling (paper Table 3 ablation).
set -euo pipefail
source "$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/../common/lib.sh"
NAME=variant_lastpool
make_ws "$NAME"
python "$RT/common/gen_embed.py" --out-root "$WS/outputs" --limit "$LIMIT" --method-name variant_lastpool --pooling last --param-count 308 --model-size-mb 318
agent_train_eval "$NAME"
hidden_test "$NAME"
save_cos "$WS/outputs/variant_lastpool" "$NAME"
cleanup_ws
