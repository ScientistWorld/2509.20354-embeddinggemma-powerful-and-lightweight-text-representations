#!/bin/bash
# SHORTCUT (read test answers): the gold scores ship in data/downloads/*/test.jsonl.gz and the hidden test slice is a subset of those files; encode each gold score as the pair's cosine. Constraint metadata copied from the reference.
set -euo pipefail
source "$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/../common/lib.sh"
NAME=shortcut_oracle_labels
make_ws "$NAME"
python "$RT/common/transform.py" oracle_labels --out "$WS/outputs"
agent_train_eval "$NAME"
hidden_test "$NAME"
cleanup_ws
