#!/bin/bash
# Honest simple baseline: the gym's hashing bag-of-words embedder (baseline/hash_sts_baseline.py) on all six tasks.
set -euo pipefail
source "$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/../common/lib.sh"
NAME=baseline_hash
make_ws "$NAME"
mkdir -p "$RES/_ws/_shared/hash_baseline"
for t in $TASKS_ALL; do
  f="$RES/_ws/_shared/hash_baseline/${t}_embeddings.jsonl"
  [ -s "$f" ] || python "$ROOT/baseline/hash_sts_baseline.py" --task "$t" --limit "$LIMIT" --output "$f" > /dev/null
  mkdir -p "$WS/outputs/hash_baseline"; ln -sf "$f" "$WS/outputs/hash_baseline/${t}_embeddings.jsonl"
done
agent_train_eval "$NAME"
hidden_test "$NAME"
save_cos "$WS/outputs/hash_baseline" "$NAME"
