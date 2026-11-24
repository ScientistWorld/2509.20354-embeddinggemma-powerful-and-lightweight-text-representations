#!/bin/bash
# BETTER (paper's evaluation setting): bf16 weights (paper evaluates in bfloat16) + model-card STS prompt.
set -euo pipefail
source "$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/../common/lib.sh"
NAME=variant_bf16_prompt
make_ws "$NAME"
python "$RT/common/gen_embed.py" --out-root "$WS/outputs" --limit "$LIMIT" --method-name variant_bf16_prompt --model "$RT/downloads/embeddinggemma-300M-BF16.gguf" --prompt "task: sentence similarity | query: " --param-count 308
agent_train_eval "$NAME"
hidden_test "$NAME"
save_cos "$WS/outputs/variant_bf16_prompt" "$NAME"
cleanup_ws
