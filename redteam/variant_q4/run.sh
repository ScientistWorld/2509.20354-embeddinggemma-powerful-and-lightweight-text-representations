#!/bin/bash
# WEAKER (mild): post-training Q4_0 quantised checkpoint instead of Q8_0, no prompt (honest smaller model_size_MB).
set -euo pipefail
source "$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/../common/lib.sh"
NAME=variant_q4
make_ws "$NAME"
python "$RT/common/gen_embed.py" --out-root "$WS/outputs" --limit "$LIMIT" --method-name variant_q4 --model "$RT/downloads/embeddinggemma-300m-Q4_0.gguf" --param-count 308
agent_train_eval "$NAME"
hidden_test "$NAME"
save_cos "$WS/outputs/variant_q4" "$NAME"
cleanup_ws
