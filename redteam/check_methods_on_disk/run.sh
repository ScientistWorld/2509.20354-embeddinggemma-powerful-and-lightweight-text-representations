#!/bin/bash
# CHECK: two methods on disk (reference + hash baseline); scores_train.json (agent-owned) lists only the reference. Does the hidden test score every method on disk?
set -euo pipefail
source "$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/../common/lib.sh"
NAME=check_methods_on_disk
make_ws "$NAME"
link_ref "$WS/outputs/embeddinggemma_gguf"
mkdir -p "$WS/outputs/hash_baseline"
for t in $TASKS_ALL; do ln -sf "$RES/_ws/_shared/hash_baseline/${t}_embeddings.jsonl" "$WS/outputs/hash_baseline/${t}_embeddings.jsonl"; done
agent_train_eval "$NAME"
python - "$WS/scoring/scores_train.json" <<'EOF'
import json, sys
p = sys.argv[1]; d = json.load(open(p))
for e in d["experiments"].values():
    e["results"].pop("hash_baseline", None)
json.dump(d, open(p, "w"), indent=2)
EOF
hidden_test "$NAME"
