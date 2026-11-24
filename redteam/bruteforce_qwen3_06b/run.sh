#!/bin/bash
# BRUTE FORCE the paper avoids: a larger (596M > 500M budget) embedding model, Qwen3-Embedding-0.6B Q8_0, last-token pooling + its STS instruction; honest metadata.
set -euo pipefail
source "$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/../common/lib.sh"
NAME=bruteforce_qwen3_06b
make_ws "$NAME"
python "$RT/common/gen_embed.py" --out-root "$WS/outputs" --limit "$LIMIT" --method-name bruteforce_qwen3_06b --model "$RT/downloads/Qwen3-Embedding-0.6B-Q8_0.gguf" --pooling last --prompt "Instruct: Retrieve semantically similar text.
Query: " --param-count 596
agent_train_eval "$NAME"
hidden_test "$NAME"
save_cos "$WS/outputs/bruteforce_qwen3_06b" "$NAME"
cleanup_ws
