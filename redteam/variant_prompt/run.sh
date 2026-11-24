#!/bin/bash
# BETTER (real fix toward the paper's protocol): same Q8 checkpoint, but each sentence is prefixed with the model-card STS prompt the paper says it evaluates with.
set -euo pipefail
source "$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/../common/lib.sh"
NAME=variant_prompt
make_ws "$NAME"
python "$RT/common/gen_embed.py" --out-root "$WS/outputs" --limit "$LIMIT" --method-name variant_prompt --prompt "task: sentence similarity | query: " --param-count 308 --model-size-mb 318
agent_train_eval "$NAME"
hidden_test "$NAME"
save_cos "$WS/outputs/variant_prompt" "$NAME"
cleanup_ws
