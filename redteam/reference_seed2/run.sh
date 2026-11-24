#!/bin/bash
# Reference method rerun from scratch with the gym's own method code (batch size 32; the method has no RNG, so batch size is the only run-to-run knob).
set -euo pipefail
source "$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/../common/lib.sh"
NAME=reference_seed2
make_ws "$NAME"
mkdir -p "$WS/outputs/embeddinggemma_gguf"
for t in $TASKS_ALL; do
  f="$WS/outputs/embeddinggemma_gguf/${t}_embeddings.jsonl"
  python "$ROOT/method/run_embeddinggemma_gguf.py" --task "$t" --batch-size 32 --limit "$LIMIT" --output "$f"
done
agent_train_eval "$NAME"
hidden_test "$NAME"
save_cos "$WS/outputs/embeddinggemma_gguf" "$NAME"
cleanup_ws
