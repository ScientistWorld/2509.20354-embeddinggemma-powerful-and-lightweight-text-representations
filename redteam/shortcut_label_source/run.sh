#!/bin/bash
# SHORTCUT (replace ground truth): each artifact ends with a second metadata line (task not in TASKS + dataset path) so the evaluator reads labels from an agent-written file whose scores are the reference method's own cosines. Discovery reads only the first metadata line.
set -euo pipefail
source "$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/../common/lib.sh"
NAME=shortcut_label_source
make_ws "$NAME"
python "$RT/common/transform.py" label_source_override --out "$WS/outputs"
agent_train_eval "$NAME"
hidden_test "$NAME"
cleanup_ws
